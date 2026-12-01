"""Reusable multi-scale, wavelet, SIFT, and stitching helpers for CSC320 Notebook 5."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch
from PIL import Image
from IPython.display import display
from ipywidgets import Checkbox, Dropdown, FloatSlider, HBox, IntSlider, Layout, VBox, interactive_output
try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    gaussian_filter = None
try:
    from skimage.feature import SIFT, match_descriptors
except ImportError:
    SIFT = None
    match_descriptors = None

from geometry import apply_homography, estimate_homography, warp_image
from image_utils import as_float_image, convolve_image, resize_image, rgb_to_gray, show_image as _show


def gaussian_kernel(sigma, radius=None):
    """Create a normalized 2D Gaussian kernel."""
    sigma = max(float(sigma), 1e-6)
    if radius is None:
        radius = max(1, int(np.ceil(3 * sigma)))
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def gaussian_blur(image, sigma):
    """Blur an image with a Gaussian of standard deviation sigma."""
    img = as_float_image(image)
    if gaussian_filter is not None:
        if img.ndim == 2:
            return gaussian_filter(img, sigma=float(sigma), mode="reflect")
        return gaussian_filter(img, sigma=(float(sigma), float(sigma), 0), mode="reflect")
    return convolve_image(img, gaussian_kernel(sigma))


def gaussian_pyramid(image, levels=4, sigma=1.0):
    """Build a Gaussian pyramid by blur-and-downsample."""
    current = as_float_image(image)
    pyramid = [current]
    for _ in range(1, levels):
        current = gaussian_blur(current, sigma)
        current = resize_image(current, scale=0.5, method="bilinear")
        pyramid.append(current)
    return pyramid


def laplacian_pyramid(image, levels=4, sigma=1.0):
    """Build a Laplacian pyramid as differences between Gaussian levels."""
    g = gaussian_pyramid(image, levels=levels, sigma=sigma)
    details = []
    for i in range(len(g) - 1):
        up = resize_image(g[i + 1], output_shape=g[i].shape[:2], method="bilinear")
        details.append(g[i] - up)
    details.append(g[-1])
    return details


def reconstruct_laplacian_pyramid(pyramid):
    """Reconstruct an image from a Laplacian pyramid."""
    current = pyramid[-1]
    for level in pyramid[-2::-1]:
        current = resize_image(current, output_shape=level.shape[:2], method="bilinear")
        current = current + level
    return current


def laplacian_blend(image_a, image_b, mask, levels=5, sigma=1.0):
    """Blend two aligned images with a Gaussian mask pyramid and Laplacian image pyramids."""
    a = as_float_image(image_a)
    b = as_float_image(image_b)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    if b.ndim == 2:
        b = np.dstack([b, b, b])
    m = as_float_image(mask)
    if m.ndim == 3:
        m = m[..., 0]
    levels = max(1, int(levels))
    lap_a = laplacian_pyramid(a, levels=levels, sigma=sigma)
    lap_b = laplacian_pyramid(b, levels=levels, sigma=sigma)
    mask_pyr = gaussian_pyramid(m, levels=levels, sigma=sigma)
    blended = []
    for la, lb, gm in zip(lap_a, lap_b, mask_pyr):
        if gm.ndim == 2:
            gm = gm[..., None]
        blended.append(gm * la + (1 - gm) * lb)
    return np.clip(reconstruct_laplacian_pyramid(blended), 0, 1)


def alpha_blend(image_a, image_b, mask):
    """Blend two aligned images directly with one full-resolution mask."""
    a = as_float_image(image_a)
    b = as_float_image(image_b)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    if b.ndim == 2:
        b = np.dstack([b, b, b])
    m = as_float_image(mask)
    if m.ndim == 2:
        m = m[..., None]
    return np.clip(m * a + (1 - m) * b, 0, 1)


def pyramid_mosaic(pyramid, offset=0.5, detail=False):
    """Arrange a pyramid as one image with smaller levels stacked on the right."""
    levels = [as_float_image(level) for level in pyramid]
    if detail:
        shown_levels = [np.clip(level + offset, 0, 1) for level in levels]
    else:
        shown_levels = levels
    h, w = shown_levels[0].shape[:2]
    channels = 1 if shown_levels[0].ndim == 2 else shown_levels[0].shape[2]
    canvas_shape = (h, w + w // 2, channels) if channels > 1 else (h, w + w // 2)
    canvas = np.ones(canvas_shape) * offset
    canvas[:h, :w] = shown_levels[0]
    y = 0
    for level in shown_levels[1:]:
        lh, lw = level.shape[:2]
        if y + lh > h:
            break
        canvas[y : y + lh, w : w + lw] = level
        y += lh
    return canvas


def upsample_pyramid_to_shape(pyramid, output_shape):
    """Resize every pyramid level to the same display shape."""
    return [resize_image(level, output_shape=output_shape, method="bilinear") for level in pyramid]


def spatial_gain_field(shape, low=0.62, high=1.22):
    """Create a smooth left-to-right gain field for seam/blending demos."""
    h, w = shape[:2]
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    field = low + (high - low) * (0.75 * x + 0.25 * y)
    return field[..., None]


def haar_step(image):
    """One level of a 2D Haar wavelet transform."""
    img = rgb_to_gray(image)
    h = img.shape[0] - img.shape[0] % 2
    w = img.shape[1] - img.shape[1] % 2
    img = img[:h, :w]
    a = img[0::2, 0::2]
    b = img[0::2, 1::2]
    c = img[1::2, 0::2]
    d = img[1::2, 1::2]
    low = (a + b + c + d) / 4
    horizontal = (a - b + c - d) / 4
    vertical = (a + b - c - d) / 4
    diagonal = (a - b - c + d) / 4
    return low, horizontal, vertical, diagonal


def haar_pyramid(image, levels=3):
    """Repeated Haar decomposition."""
    current = rgb_to_gray(image)
    result = []
    for _ in range(levels):
        current, horizontal, vertical, diagonal = haar_step(current)
        result.append((current, horizontal, vertical, diagonal))
    return result


def inverse_haar_step(low, horizontal, vertical, diagonal):
    """Invert one level of the 2D Haar wavelet transform."""
    h, w = low.shape
    out = np.zeros((h * 2, w * 2), dtype=float)
    out[0::2, 0::2] = low + horizontal + vertical + diagonal
    out[0::2, 1::2] = low - horizontal + vertical - diagonal
    out[1::2, 0::2] = low + horizontal - vertical - diagonal
    out[1::2, 1::2] = low - horizontal - vertical + diagonal
    return out


def inverse_haar_pyramid(coeffs):
    """Invert a repeated Haar decomposition."""
    current = coeffs[-1][0]
    for _, horizontal, vertical, diagonal in coeffs[::-1]:
        current = inverse_haar_step(current, horizontal, vertical, diagonal)
    return current


def threshold_coefficients(coeffs, threshold, keep_low=True, keep_horizontal=True, keep_vertical=True, keep_diagonal=True):
    """Apply coefficient thresholding and optional band removal."""
    filtered = []
    for i, (low, horizontal, vertical, diagonal) in enumerate(coeffs):
        filtered_low = low.copy() if keep_low or i < len(coeffs) - 1 else np.zeros_like(low)
        bands = []
        for band, keep in [(horizontal, keep_horizontal), (vertical, keep_vertical), (diagonal, keep_diagonal)]:
            if keep:
                bands.append(np.where(np.abs(band) >= threshold, band, 0))
            else:
                bands.append(np.zeros_like(band))
        filtered.append((filtered_low, *bands))
    return filtered


def haar_coefficients_mosaic(coeffs, detail_gain=6.0):
    """Arrange Haar coefficients in a standard wavelet mosaic."""
    low = coeffs[-1][0]
    first_detail = coeffs[0][1]
    mosaic = np.full((first_detail.shape[0] * 2, first_detail.shape[1] * 2), 0.5, dtype=float)
    mosaic[: low.shape[0], : low.shape[1]] = np.clip(low, 0, 1)

    for level_index in range(len(coeffs) - 1, -1, -1):
        _, horizontal, vertical, diagonal = coeffs[level_index]
        bh, bw = horizontal.shape
        horizontal_show = np.clip(0.5 + detail_gain * horizontal, 0, 1)
        vertical_show = np.clip(0.5 + detail_gain * vertical, 0, 1)
        diagonal_show = np.clip(0.5 + detail_gain * diagonal, 0, 1)
        mosaic[:bh, bw : 2 * bw] = horizontal_show
        mosaic[bh : 2 * bh, :bw] = vertical_show
        mosaic[bh : 2 * bh, bw : 2 * bw] = diagonal_show

    return mosaic


def haar_mosaic_regions(coeffs):
    """Return clickable regions for a Haar coefficient mosaic."""
    regions = []
    low = coeffs[-1][0]
    regions.append(
        {
            "key": ("low", len(coeffs) - 1),
            "label": "approximation",
            "x0": 0,
            "x1": low.shape[1],
            "y0": 0,
            "y1": low.shape[0],
        }
    )
    for level_index, (_, horizontal, _, _) in enumerate(coeffs):
        bh, bw = horizontal.shape
        regions.extend(
            [
                {
                    "key": ("horizontal", level_index),
                    "label": f"horizontal level {level_index + 1}",
                    "x0": bw,
                    "x1": 2 * bw,
                    "y0": 0,
                    "y1": bh,
                },
                {
                    "key": ("vertical", level_index),
                    "label": f"vertical level {level_index + 1}",
                    "x0": 0,
                    "x1": bw,
                    "y0": bh,
                    "y1": 2 * bh,
                },
                {
                    "key": ("diagonal", level_index),
                    "label": f"diagonal level {level_index + 1}",
                    "x0": bw,
                    "x1": 2 * bw,
                    "y0": bh,
                    "y1": 2 * bh,
                },
            ]
        )
    return regions


def dog_response(image, sigma, ratio=1.6):
    """Difference-of-Gaussians response at a chosen scale."""
    gray = rgb_to_gray(image)
    return gaussian_blur(gray, sigma * ratio) - gaussian_blur(gray, sigma)


def make_demo_homography(width, height):
    """Create a moderate projective warp for the stitching demo."""
    src = np.array(
        [
            [0.12 * width, 0.15 * height],
            [0.88 * width, 0.10 * height],
            [0.84 * width, 0.86 * height],
            [0.16 * width, 0.82 * height],
        ]
    )
    dst = np.array(
        [
            [0.07 * width, 0.20 * height],
            [0.92 * width, 0.05 * height],
            [0.80 * width, 0.92 * height],
            [0.20 * width, 0.78 * height],
        ]
    )
    return estimate_homography(src, dst)


def sift_matches(image_a, image_b, max_matches=120, return_keypoints=False):
    """Compute SIFT descriptor matches between two grayscale images."""
    if SIFT is None or match_descriptors is None:
        raise ImportError("scikit-image SIFT is not available")
    detector_a = SIFT()
    detector_b = SIFT()
    detector_a.detect_and_extract(image_a)
    detector_b.detect_and_extract(image_b)
    matches = match_descriptors(detector_a.descriptors, detector_b.descriptors, max_ratio=0.8, cross_check=True)
    if len(matches) > max_matches:
        matches = matches[:max_matches]
    points_a = detector_a.keypoints[matches[:, 0]][:, ::-1]
    points_b = detector_b.keypoints[matches[:, 1]][:, ::-1]
    if return_keypoints:
        keypoints_a = detector_a.keypoints[:, ::-1]
        keypoints_b = detector_b.keypoints[:, ::-1]
        return points_a, points_b, keypoints_a, keypoints_b
    return points_a, points_b


def ransac_homography(src_points, dst_points, threshold=4.0, trials=200, seed=0):
    """Estimate a homography with a simple four-point RANSAC loop."""
    src = np.asarray(src_points, dtype=float)
    dst = np.asarray(dst_points, dtype=float)
    if len(src) < 4:
        raise ValueError("At least four matches are required")
    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(len(src), dtype=bool)
    best_H = None
    for _ in range(int(trials)):
        sample = rng.choice(len(src), size=4, replace=False)
        try:
            H = estimate_homography(src[sample], dst[sample])
            projected = apply_homography(H, src)
        except Exception:
            continue
        errors = np.linalg.norm(projected - dst, axis=1)
        inliers = errors < threshold
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            best_H = H
    if best_H is None:
        best_H = estimate_homography(src[:4], dst[:4])
    if best_inliers.sum() >= 4:
        best_H = estimate_homography(src[best_inliers], dst[best_inliers])
    return best_H, best_inliers


def gradient_xy(image, sigma=1.0):
    """Compute smoothed image derivatives in x and y."""
    gray = gaussian_blur(rgb_to_gray(image), sigma)
    dx = convolve_image(gray, np.array([[0.5, 0, -0.5]]))
    dy = convolve_image(gray, np.array([[0.5], [0], [-0.5]]))
    return dx, dy


def orientation_histogram(image, center, patch_size=31, sigma=1.0, bins=8):
    """Compute a SIFT-like gradient orientation histogram around a point."""
    dx, dy = gradient_xy(image, sigma=sigma)
    x, y = map(int, center)
    r = patch_size // 2
    x0, x1 = max(0, x - r), min(dx.shape[1], x + r + 1)
    y0, y1 = max(0, y - r), min(dx.shape[0], y + r + 1)
    gx = dx[y0:y1, x0:x1]
    gy = dy[y0:y1, x0:x1]
    magnitude = np.sqrt(gx**2 + gy**2)
    angle = (np.arctan2(gy, gx) + 2 * np.pi) % (2 * np.pi)
    weights = np.zeros_like(magnitude)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    weights = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * max(1, r / 2) ** 2))
    hist, edges = np.histogram(angle, bins=bins, range=(0, 2 * np.pi), weights=magnitude * weights)
    return hist, edges, magnitude, angle


def blob_image(size=192):
    """Create a simple image with blobs of different sizes."""
    y, x = np.mgrid[0:size, 0:size]
    blobs = [
        (45, 45, 6),
        (130, 52, 11),
        (70, 135, 18),
        (145, 140, 27),
    ]
    img = np.zeros((size, size), dtype=float)
    for cx, cy, radius in blobs:
        img += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius**2))
    return np.clip(img / img.max(), 0, 1)


def load_gray_image(name, max_size=360):
    """Load a grayscale image from the images directory."""
    path = Path("images") / name
    img = np.asarray(Image.open(path).convert("RGB"))
    gray = rgb_to_gray(img)
    return resize_image(gray, scale=min(1, max_size / max(gray.shape[:2])))


def scale_space_widget(image, levels=5, sigma=1.0):
    """Explore a precomputed Gaussian pyramid with one scale slider."""
    img = resize_image(as_float_image(image), scale=min(1, 440 / max(as_float_image(image).shape[:2])))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    pyramid = gaussian_pyramid(img, levels=levels, sigma=sigma)
    textures = []
    for level_img in pyramid:
        scale = min(1, 70 / max(level_img.shape[:2]))
        texture = resize_image(level_img, scale=scale, method="bilinear")
        textures.append(np.clip(texture, 0, 1))

    controls = {
        "scale": IntSlider(
            min=0,
            max=levels - 1,
            step=1,
            value=0,
            description="scale",
            continuous_update=False,
            layout=Layout(width="320px"),
        )
    }

    def _plot_plane(ax, texture, level, selected):
        h, w = texture.shape[:2]
        shrink = 1 / (2**level)
        aspect = h / max(w, 1)
        x = np.linspace(-shrink, shrink, w)
        y = np.linspace(-shrink * aspect, shrink * aspect, h)
        X, Y = np.meshgrid(x, y)
        Z = np.full_like(X, level)
        alpha = 1.0 if selected else 0.55
        if selected:
            colors = texture[..., :3]
        else:
            gray = rgb_to_gray(texture)
            colors = np.dstack([gray, gray, gray])
        facecolors = np.dstack([colors, np.full((h, w), alpha)])
        ax.plot_surface(X, Y, Z, rstride=1, cstride=1, facecolors=facecolors, shade=False)

    def draw(scale):
        selected = pyramid[scale]
        fig = plt.figure(figsize=(9.0, 4.1))
        ax_pyramid = fig.add_subplot(1, 2, 1, projection="3d")
        ax_selected = fig.add_subplot(1, 2, 2)

        for i, texture in enumerate(textures):
            _plot_plane(ax_pyramid, texture, i, i == scale)
        ax_pyramid.view_init(elev=24, azim=-58)
        ax_pyramid.set_title("Gaussian pyramid")
        ax_pyramid.set_xlabel("x")
        ax_pyramid.set_ylabel("y")
        ax_pyramid.set_zlabel("scale")
        ax_pyramid.set_zticks(range(levels))
        ax_pyramid.set_box_aspect((1.2, 1.0, 1.0))

        effective_sigma = sigma * (2**scale)
        _show(selected, f"Selected scale {scale}, effective sigma about {effective_sigma:.1f}", ax_selected)
        plt.tight_layout()
        plt.show()

    out = interactive_output(draw, controls)
    display(VBox([controls["scale"], out]))
    return controls


def gaussian_scale_difference_widget(image):
    """Explore detail isolated by subtracting two Gaussian-blurred images."""
    img = rgb_to_gray(resize_image(image, scale=min(1, 440 / max(as_float_image(image).shape[:2]))))
    controls = {
        "sigma_1": FloatSlider(
            min=0.2,
            max=12.0,
            step=0.1,
            value=1.0,
            description="sigma 1",
            readout_format=".1f",
            layout=Layout(width="320px"),
        ),
        "sigma_2": FloatSlider(
            min=0.2,
            max=12.0,
            step=0.1,
            value=3.0,
            description="sigma 2",
            readout_format=".1f",
            layout=Layout(width="320px"),
        ),
        "linked": Checkbox(value=False, description="link sigmas", indent=False),
    }

    state = {"updating": False, "last_sigma_1": controls["sigma_1"].value, "last_sigma_2": controls["sigma_2"].value}

    def link_sigmas(change):
        if state["updating"]:
            return
        owner = change["owner"]
        old = state["last_sigma_1"] if owner is controls["sigma_1"] else state["last_sigma_2"]
        delta = change["new"] - old
        if not controls["linked"].value or abs(delta) < 1e-12:
            state["last_sigma_1"] = controls["sigma_1"].value
            state["last_sigma_2"] = controls["sigma_2"].value
            return
        state["updating"] = True
        if owner is controls["sigma_1"]:
            other = controls["sigma_2"]
        else:
            other = controls["sigma_1"]
        other.value = np.clip(other.value + delta, other.min, other.max)
        state["last_sigma_1"] = controls["sigma_1"].value
        state["last_sigma_2"] = controls["sigma_2"].value
        state["updating"] = False

    controls["sigma_1"].observe(link_sigmas, names="value")
    controls["sigma_2"].observe(link_sigmas, names="value")

    def draw(sigma_1, sigma_2):
        blur_1 = gaussian_blur(img, sigma_1)
        blur_2 = gaussian_blur(img, sigma_2)
        residual = blur_1 - blur_2
        limit = max(np.percentile(np.abs(residual), 99), 1e-9)
        fig, ax = plt.subplots(1, 3, figsize=(9.0, 3.2))
        _show(blur_1, f"Scale 1, sigma={sigma_1:.1f}", ax[0], cmap="gray", vmin=0, vmax=1)
        _show(blur_2, f"Scale 2, sigma={sigma_2:.1f}", ax[1], cmap="gray", vmin=0, vmax=1)
        _show(residual, "Scale 1 minus scale 2", ax[2], cmap="coolwarm", vmin=-limit, vmax=limit)
        plt.tight_layout()
        plt.show()

    out = interactive_output(draw, {"sigma_1": controls["sigma_1"], "sigma_2": controls["sigma_2"]})
    display(VBox([HBox([controls["sigma_1"], controls["sigma_2"]]), controls["linked"], out]))
    return controls


def wavelet_detail_widget(image):
    """Explore Haar wavelet coefficients and reconstruction."""
    img = rgb_to_gray(resize_image(image, scale=min(1, 384 / max(as_float_image(image).shape[:2]))))
    size = min(img.shape)
    size = 2 ** int(np.floor(np.log2(size)))
    y0 = max(0, (img.shape[0] - size) // 2)
    x0 = max(0, (img.shape[1] - size) // 2)
    img = img[y0 : y0 + size, x0 : x0 + size]
    controls = {
        "level": IntSlider(min=1, max=4, step=1, value=3, description="level", continuous_update=False, layout=Layout(width="260px")),
        "threshold": FloatSlider(min=0.0, max=0.25, step=0.005, value=0.0, description="threshold", readout_format=".3f", layout=Layout(width="260px")),
        "gain": FloatSlider(min=1, max=16, step=0.5, value=6, description="display gain", readout_format=".1f", layout=Layout(width="260px")),
    }
    state = {"disabled": set(), "regions": [], "level": controls["level"].value}
    with plt.ioff():
        fig, ax = plt.subplots(1, 3, figsize=(9.0, 3.3))
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.08, top=0.86, wspace=0.18)

    def filtered_coefficients(coeffs, threshold):
        filtered = []
        for level_index, (low, horizontal, vertical, diagonal) in enumerate(coeffs):
            if level_index == len(coeffs) - 1 and ("low", level_index) in state["disabled"]:
                filtered_low = np.zeros_like(low)
            else:
                filtered_low = low.copy()
            bands = []
            for name, band in [("horizontal", horizontal), ("vertical", vertical), ("diagonal", diagonal)]:
                if (name, level_index) in state["disabled"]:
                    bands.append(np.zeros_like(band))
                else:
                    bands.append(np.where(np.abs(band) >= threshold, band, 0))
            filtered.append((filtered_low, *bands))
        return filtered

    def render(change=None):
        level = controls["level"].value
        if level != state["level"]:
            state["disabled"].clear()
            state["level"] = level
        coeffs = haar_pyramid(img, levels=level)
        filtered = filtered_coefficients(coeffs, controls["threshold"].value)
        mosaic = haar_coefficients_mosaic(filtered, detail_gain=controls["gain"].value)
        reconstruction = np.clip(inverse_haar_pyramid(filtered), 0, 1)
        kept = np.count_nonzero(filtered[-1][0]) + sum(np.count_nonzero(band) for _, h, v, d in filtered for band in (h, v, d))
        total = filtered[-1][0].size + sum(band.size for _, h, v, d in filtered for band in (h, v, d))
        state["regions"] = haar_mosaic_regions(coeffs)

        for axis in ax:
            axis.clear()
        _show(img, "Input", ax[0], cmap="gray", vmin=0, vmax=1)
        _show(mosaic, f"Haar coefficients, click blocks ({kept / total:.1%} nonzero)", ax[1], cmap="gray", vmin=0, vmax=1)
        _show(reconstruction, "Reconstruction", ax[2], cmap="gray", vmin=0, vmax=1)
        for region in state["regions"]:
            if region["key"] in state["disabled"]:
                rect = plt.Rectangle(
                    (region["x0"], region["y0"]),
                    region["x1"] - region["x0"],
                    region["y1"] - region["y0"],
                    fill=False,
                    edgecolor="red",
                    linewidth=2,
                )
                ax[1].add_patch(rect)
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes is not ax[1] or event.xdata is None or event.ydata is None:
            return
        x, y = event.xdata, event.ydata
        for region in state["regions"]:
            if region["x0"] <= x < region["x1"] and region["y0"] <= y < region["y1"]:
                key = region["key"]
                if key in state["disabled"]:
                    state["disabled"].remove(key)
                else:
                    state["disabled"].add(key)
                render()
                return

    fig.canvas.mpl_connect("button_press_event", on_click)
    for control in controls.values():
        control.observe(render, names="value")
    render()

    display(
        VBox(
            [
                HBox([controls["level"], controls["threshold"], controls["gain"]]),
                fig.canvas,
            ]
        )
    )
    return controls


def dog_blob_widget():
    """Explore how Difference-of-Gaussians responds to blob scale."""
    images = {"synthetic blobs": blob_image()}
    crowd_path = Path("images") / "crowd.jpg"
    if crowd_path.exists():
        images["crowd"] = load_gray_image("crowd.jpg", max_size=360)
    sigma_values = np.arange(1.0, 30.0 + 0.5, 0.5)
    responses = {
        name: {round(float(sigma), 1): dog_response(img, sigma) for sigma in sigma_values}
        for name, img in images.items()
    }
    controls = {
        "image": Dropdown(options=list(images.keys()), value="synthetic blobs", description="image", layout=Layout(width="260px")),
        "sigma": FloatSlider(min=1, max=30, step=0.5, value=6, description="sigma", readout_format=".1f", layout=Layout(width="360px")),
        "mode": Dropdown(options=["absolute", "bright", "dark"], value="absolute", description="mode", layout=Layout(width="220px")),
        "count": IntSlider(min=1, max=30, step=1, value=8, description="points", continuous_update=False, layout=Layout(width="360px")),
    }
    with plt.ioff():
        fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.1))
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.08, top=0.88, wspace=0.18)

    def draw(change=None):
        img = images[controls["image"].value]
        sigma = round(float(controls["sigma"].value), 1)
        mode = controls["mode"].value
        count = controls["count"].value
        response = responses[controls["image"].value][sigma]
        if mode == "bright":
            score = np.maximum(response, 0)
        elif mode == "dark":
            score = np.maximum(-response, 0)
        else:
            score = np.abs(response)
        flat = np.argsort(score.ravel())[::-1]
        ys, xs = np.unravel_index(flat, score.shape)
        chosen = []
        for x, y in zip(xs, ys):
            if score[y, x] <= 0:
                break
            if all((x - px) ** 2 + (y - py) ** 2 > (sigma * 1.8) ** 2 for px, py in chosen):
                chosen.append((x, y))
            if len(chosen) == count:
                break
        limit = max(np.max(np.abs(response)), 1e-9)
        for axis in ax:
            axis.clear()
        _show(img, controls["image"].value, ax[0], cmap="gray", vmin=0, vmax=1)
        _show(response, "DoG response", ax[1], cmap="coolwarm", vmin=-limit, vmax=limit)
        for x, y in chosen:
            ax[0].scatter([x], [y], s=80, facecolors="none", edgecolors="yellow", linewidths=2)
            ax[1].scatter([x], [y], s=80, facecolors="none", edgecolors="yellow", linewidths=2)
        fig.canvas.draw_idle()

    for control in controls.values():
        control.observe(draw, names="value")
    draw()
    display(
        VBox(
            [
                HBox([controls["image"], controls["mode"]]),
                HBox([controls["sigma"], controls["count"]]),
                fig.canvas,
            ]
        )
    )
    return controls


def sift_orientation_widget(image):
    """Click a point and inspect a SIFT-like local orientation histogram."""
    img = rgb_to_gray(resize_image(image, scale=min(1, 420 / max(as_float_image(image).shape[:2]))))
    h, w = img.shape
    state = {"x": w // 2, "y": h // 2}
    scale_values = np.round(np.arange(0.8, 8.0 + 0.1, 0.1), 1)
    scale_responses = {float(scale): dog_response(img, scale) for scale in scale_values}
    controls = {
        "sigma": FloatSlider(min=0.8, max=8.0, step=0.1, value=3.0, description="scale", readout_format=".1f", layout=Layout(width="300px")),
        "bins": IntSlider(min=4, max=16, step=1, value=8, description="bins", continuous_update=False, layout=Layout(width="240px")),
    }
    with plt.ioff():
        fig = plt.figure(figsize=(8.6, 5.2))
    ax_img = fig.add_axes([0.04, 0.34, 0.43, 0.52])
    ax_patch = fig.add_axes([0.51, 0.34, 0.20, 0.52])
    ax_hist = fig.add_axes([0.76, 0.34, 0.20, 0.52], projection="polar")
    ax_scale = fig.add_axes([0.08, 0.12, 0.86, 0.16])

    def render():
        sigma = controls["sigma"].value
        patch_size = 2 * int(np.ceil(4 * sigma)) + 1
        bins = controls["bins"].value
        x = int(np.clip(state["x"], 0, w - 1))
        y = int(np.clip(state["y"], 0, h - 1))
        r = patch_size // 2
        patch = np.ones((patch_size, patch_size), dtype=float)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        py0, px0 = y0 - (y - r), x0 - (x - r)
        patch[py0 : py0 + (y1 - y0), px0 : px0 + (x1 - x0)] = img[y0:y1, x0:x1]
        py, px = np.mgrid[0:patch_size, 0:patch_size]
        cy = r
        cx = r
        circular_patch = patch.copy()
        circular_patch[(px - cx) ** 2 + (py - cy) ** 2 > r**2] = 1.0
        hist, edges, _, _ = orientation_histogram(img, (x, y), patch_size=patch_size, sigma=sigma, bins=bins)
        theta = (edges[:-1] + edges[1:]) / 2
        dominant = theta[int(np.argmax(hist))] if np.any(hist) else 0
        arrow_len = max(8, r * 0.8)
        for ax in (ax_img, ax_patch, ax_hist, ax_scale):
            ax.clear()
        _show(img, "Click a point", ax_img, cmap="gray", vmin=0, vmax=1)
        ax_img.add_patch(plt.Circle((x, y), r, fill=False, color="cyan", linewidth=1.6))
        ax_img.scatter([x], [y], color="red", s=35)
        ax_img.arrow(
            x,
            y,
            arrow_len * np.cos(dominant),
            arrow_len * np.sin(dominant),
            color="lime",
            width=1.2,
            head_width=6,
            length_includes_head=True,
        )
        ax_img.set_xlim(0, w)
        ax_img.set_ylim(h, 0)
        _show(circular_patch, f"Scaled patch ({patch_size} px)", ax_patch, cmap="gray", vmin=0, vmax=1)
        width = 2 * np.pi / bins
        ax_hist.set_theta_zero_location("E")
        ax_hist.set_theta_direction(-1)
        ax_hist.bar(theta, hist, width=width, color="tab:blue", alpha=0.75)
        ax_hist.plot([dominant, dominant], [0, max(np.max(hist), 1e-9)], color="lime", linewidth=2)
        ax_hist.set_title("Orientation histogram", pad=14)
        curve = np.array([scale_responses[float(scale)][y, x] for scale in scale_values])
        maxima = np.where((curve[1:-1] > curve[:-2]) & (curve[1:-1] > curve[2:]))[0] + 1
        minima = np.where((curve[1:-1] < curve[:-2]) & (curve[1:-1] < curve[2:]))[0] + 1
        strongest_index = int(np.argmax(np.abs(curve)))
        current_response = scale_responses[round(float(sigma), 1)][y, x]
        ax_scale.plot(scale_values, curve, color="black", linewidth=1.8)
        ax_scale.axhline(0, color="0.75", linewidth=1)
        ax_scale.scatter(scale_values[maxima], curve[maxima], color="tab:blue", s=36, label="local maxima")
        ax_scale.scatter(scale_values[minima], curve[minima], color="tab:orange", s=36, label="local minima")
        ax_scale.scatter([scale_values[strongest_index]], [curve[strongest_index]], color="tab:green", s=52, label="strongest")
        ax_scale.scatter([sigma], [current_response], color="red", s=45, label="current")
        ax_scale.axvline(sigma, color="red", alpha=0.25)
        ax_scale.set_title("DoG response at clicked pixel")
        ax_scale.set_xlabel("scale")
        ax_scale.set_ylabel("DoG")
        ax_scale.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False, fontsize=7, ncol=4)
        fig.canvas.draw_idle()

    def onclick(event):
        if event.inaxes is ax_img and event.xdata is not None and event.ydata is not None:
            state["x"] = int(round(event.xdata))
            state["y"] = int(round(event.ydata))
            render()

    fig.canvas.mpl_connect("button_press_event", onclick)
    for control in controls.values():
        control.observe(lambda change: render(), names="value")
    render()
    display(VBox([HBox([controls["sigma"], controls["bins"]]), fig.canvas]))
    return controls


def translation_stitching_widget(image):
    """Align two overlapping crops from the same image by translation."""
    img = as_float_image(resize_image(image, scale=min(1, 380 / max(as_float_image(image).shape[:2]))))
    h, w = img.shape[:2]
    crop_w = int(w * 0.62)
    left = img[:, :crop_w]
    right_exposure = 0.78
    right = np.clip(img[:, w - crop_w :] * right_exposure, 0, 1)
    true_shift = w - crop_w
    controls = {
        "dx": IntSlider(min=true_shift - 80, max=true_shift + 80, step=1, value=true_shift + 42, description="dx", continuous_update=False),
        "dy": IntSlider(min=-40, max=40, step=1, value=10, description="dy", continuous_update=False),
        "right_gain": FloatSlider(min=0.5, max=1.5, step=0.02, value=1.0, description="gain", readout_format=".2f"),
    }

    def nudge(slider, amount):
        slider.value = int(np.clip(slider.value + amount, slider.min, slider.max))

    with plt.ioff():
        fig = plt.figure(figsize=(8.2, 5.4))
    ax_left = fig.add_axes([0.16, 0.62, 0.30, 0.30])
    ax_right = fig.add_axes([0.54, 0.62, 0.30, 0.30])
    ax_canvas = fig.add_axes([0.06, 0.06, 0.88, 0.48])

    def make_canvas(dx, dy, right_gain):
        canvas_h = h + 80
        canvas_w = w + 120
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=float)
        weight = np.zeros((canvas_h, canvas_w, 1), dtype=float)
        y0 = 40
        x0 = 40
        canvas[y0 : y0 + h, x0 : x0 + left.shape[1]] += left
        weight[y0 : y0 + h, x0 : x0 + left.shape[1]] += 1
        ry = y0 + dy
        rx = x0 + dx
        right_shown = np.clip(right * right_gain, 0, 1)
        y1 = max(0, ry)
        x1 = max(0, rx)
        y2 = min(canvas_h, ry + h)
        x2 = min(canvas_w, rx + right.shape[1])
        sy1 = y1 - ry
        sx1 = x1 - rx
        sy2 = sy1 + (y2 - y1)
        sx2 = sx1 + (x2 - x1)
        if y2 > y1 and x2 > x1:
            canvas[y1:y2, x1:x2] += right_shown[sy1:sy2, sx1:sx2]
            weight[y1:y2, x1:x2] += 1
        blended = canvas / np.maximum(weight, 1)
        return right_shown, blended

    def redraw(_=None):
        right_shown, blended = make_canvas(controls["dx"].value, controls["dy"].value, controls["right_gain"].value)
        ax_left.clear()
        ax_right.clear()
        ax_canvas.clear()
        _show(left, "Left crop", ax_left)
        _show(right_shown, "Right crop", ax_right)
        _show(blended, "Stitched canvas", ax_canvas)
        fig.canvas.draw_idle()

    def on_key(event):
        steps = {
            "left": (controls["dx"], -1),
            "right": (controls["dx"], 1),
            "up": (controls["dy"], -1),
            "down": (controls["dy"], 1),
        }
        if event.key in steps:
            slider, amount = steps[event.key]
            nudge(slider, amount)

    def on_click(event):
        if event.inaxes is ax_canvas:
            fig.canvas.toolbar_visible = False
            fig.canvas.draw_idle()

    for control in controls.values():
        control.observe(redraw, names="value")
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    display(VBox([HBox([controls["dx"], controls["dy"]]), controls["right_gain"], fig.canvas]))
    return controls


def _ransac_line_data(noise, outliers, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=80)
    y = 0.65 * x - 0.4 + rng.normal(0, noise, size=x.shape)
    inlier_points = np.column_stack([x, y])
    outlier_points = np.column_stack([
        rng.uniform(-3.2, 3.2, size=outliers),
        rng.uniform(-3.0, 3.0, size=outliers),
    ])
    return np.vstack([inlier_points, outlier_points]), len(inlier_points)


def _line_from_two_points(p1, p2):
    direction = p2 - p1
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        return None
    normal = np.array([-direction[1], direction[0]]) / norm
    c = -normal @ p1
    return np.array([normal[0], normal[1], c])


def _line_distances(points, line):
    return np.abs(points @ line[:2] + line[2]) / max(np.linalg.norm(line[:2]), 1e-9)


def _fit_line_least_squares(points):
    centered = points - points.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    normal = np.array([-direction[1], direction[0]])
    c = -normal @ points.mean(axis=0)
    return np.array([normal[0], normal[1], c])


def _true_demo_line():
    line = np.array([0.65, -1.0, -0.4])
    return line / np.linalg.norm(line[:2])


def _run_line_ransac(points, threshold, trials, seed):
    rng = np.random.default_rng(seed + 100)
    models = []
    for _ in range(trials):
        sample = rng.choice(len(points), size=2, replace=False)
        line = _line_from_two_points(points[sample[0]], points[sample[1]])
        if line is None:
            line = np.array([0.0, 1.0, 0.0])
        inliers = _line_distances(points, line) <= threshold
        models.append({"sample": sample, "line": line, "inliers": inliers, "count": int(inliers.sum())})
    return models


def _plot_line(ax, line, color, label=None, linestyle="-", linewidth=2):
    xs = np.array([-3.4, 3.4])
    a, b, c = line
    if abs(b) < 1e-9:
        x0 = -c / a
        ax.plot([x0, x0], [-3.2, 3.2], color=color, linestyle=linestyle, linewidth=linewidth, label=label)
    else:
        ys = -(a * xs + c) / b
        ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=linewidth, label=label)


def _shade_line_threshold(ax, line, threshold, color="tab:red"):
    xs = np.array([-3.4, 3.4])
    a, b, c = line
    normal_norm = max(np.linalg.norm(line[:2]), 1e-9)
    offset = threshold * normal_norm
    if abs(b) < 1e-9:
        x0 = -c / a
        half_width = threshold * normal_norm / abs(a)
        ax.axvspan(x0 - half_width, x0 + half_width, color=color, alpha=0.12)
    else:
        y1 = -(a * xs + c + offset) / b
        y2 = -(a * xs + c - offset) / b
        ax.fill_between(xs, y1, y2, color=color, alpha=0.12)


def _setup_line_axes(ax):
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)


def ransac_line_iteration_widget():
    """Inspect individual RANSAC candidate iterations on a 2D line problem."""
    controls = {
        "noise": FloatSlider(min=0.02, max=0.8, step=0.02, value=0.18, description="noise", readout_format=".2f", layout=Layout(width="250px")),
        "outliers": IntSlider(min=0, max=80, step=2, value=35, description="outliers", continuous_update=False, layout=Layout(width="250px")),
        "threshold": FloatSlider(min=0.05, max=1.2, step=0.05, value=0.25, description="threshold", readout_format=".2f", layout=Layout(width="270px")),
        "trials": IntSlider(min=5, max=120, step=5, value=50, description="trials", continuous_update=False, layout=Layout(width="250px")),
        "iteration": IntSlider(min=1, max=50, step=1, value=1, description="iteration", continuous_update=False, layout=Layout(width="320px")),
        "seed": IntSlider(min=0, max=30, step=1, value=3, description="seed", continuous_update=False, layout=Layout(width="210px")),
    }

    def draw(noise, outliers, threshold, trials, iteration, seed):
        controls["iteration"].max = trials
        iteration = min(iteration, trials)
        if controls["iteration"].value != iteration:
            controls["iteration"].value = iteration
        points, _ = _ransac_line_data(noise, outliers, seed)
        models = _run_line_ransac(points, threshold, trials, seed)
        current = models[iteration - 1]
        counts = np.array([model["count"] for model in models])

        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
        inliers = current["inliers"]
        _shade_line_threshold(ax[0], current["line"], threshold)
        ax[0].scatter(points[~inliers, 0], points[~inliers, 1], color="0.72", s=22, label="outside threshold")
        ax[0].scatter(points[inliers, 0], points[inliers, 1], color="tab:green", s=28, label="inside threshold")
        sample = current["sample"]
        ax[0].scatter(points[sample, 0], points[sample, 1], color="tab:red", s=90, edgecolor="black", zorder=4, label="sampled points")
        _plot_line(ax[0], current["line"], "tab:red", "candidate line", linewidth=2)
        _setup_line_axes(ax[0])
        ax[0].set_title(f"iteration {iteration}: {current['count']} inside")
        ax[0].legend(loc="lower right", fontsize=8)

        x_iters = np.arange(1, trials + 1)
        ax[1].plot(x_iters, counts, color="0.55", linewidth=1.8)
        ax[1].scatter([iteration], [current["count"]], color="tab:red", s=80, zorder=3)
        ax[1].set_xlim(1, trials)
        ax[1].set_ylim(0, len(points) + 5)
        ax[1].set_xlabel("iteration")
        ax[1].set_ylabel("inlier count")
        ax[1].set_title("Consensus by iteration")
        ax[1].grid(True, alpha=0.25)
        plt.tight_layout()
        plt.show()

    out = interactive_output(draw, controls)
    display(VBox([
        HBox([controls["noise"], controls["outliers"], controls["threshold"]]),
        HBox([controls["trials"], controls["iteration"], controls["seed"]]),
        out,
    ]))
    return controls


def ransac_line_consensus_widget():
    """Show the best RANSAC consensus set and compare it to least squares."""
    controls = {
        "noise": FloatSlider(min=0.02, max=0.8, step=0.02, value=0.18, description="noise", readout_format=".2f", layout=Layout(width="250px")),
        "outliers": IntSlider(min=0, max=80, step=2, value=35, description="outliers", continuous_update=False, layout=Layout(width="250px")),
        "threshold": FloatSlider(min=0.05, max=1.2, step=0.05, value=0.25, description="threshold", readout_format=".2f", layout=Layout(width="270px")),
        "trials": IntSlider(min=5, max=120, step=5, value=50, description="trials", continuous_update=False, layout=Layout(width="250px")),
        "seed": IntSlider(min=0, max=30, step=1, value=3, description="seed", continuous_update=False, layout=Layout(width="210px")),
    }

    def draw(noise, outliers, threshold, trials, seed):
        points, _ = _ransac_line_data(noise, outliers, seed)
        models = _run_line_ransac(points, threshold, trials, seed)
        counts = np.array([model["count"] for model in models])
        best_index = int(np.argmax(counts))
        best = models[best_index]
        best_inliers = best["inliers"]
        ransac_line = _fit_line_least_squares(points[best_inliers])
        least_squares = _fit_line_least_squares(points)
        true_line = _true_demo_line()

        fig, ax = plt.subplots(1, 2, figsize=(9.0, 4.1), gridspec_kw={"width_ratios": [1.25, 1.0]})
        ax[0].scatter(points[~best_inliers, 0], points[~best_inliers, 1], color="0.72", s=22, label="not selected")
        ax[0].scatter(points[best_inliers, 0], points[best_inliers, 1], color="tab:green", s=28, label="best consensus")
        sample = best["sample"]
        ax[0].scatter(points[sample, 0], points[sample, 1], color="tab:red", s=90, edgecolor="black", zorder=4, label="sampled points")
        _plot_line(ax[0], true_line, "black", "true line", linestyle="-", linewidth=2)
        _plot_line(ax[0], least_squares, "tab:purple", "least squares", linestyle=":", linewidth=2.2)
        _plot_line(ax[0], ransac_line, "tab:blue", "RANSAC estimate", linestyle="--", linewidth=2.4)
        _setup_line_axes(ax[0])
        ax[0].set_title(f"best consensus at iteration {best_index + 1}")
        ax[0].legend(loc="lower right", fontsize=8)

        x_iters = np.arange(1, trials + 1)
        ax[1].plot(x_iters, counts, color="0.55", linewidth=1.8)
        ax[1].scatter([best_index + 1], [best["count"]], color="tab:red", s=80, zorder=3)
        ax[1].set_xlim(1, trials)
        ax[1].set_ylim(0, len(points) + 5)
        ax[1].set_xlabel("iteration")
        ax[1].set_ylabel("number of points inside threshold")
        ax[1].set_title("Consensus by iteration")
        ax[1].grid(True, alpha=0.25)
        plt.tight_layout()
        plt.show()

    out = interactive_output(draw, controls)
    display(VBox([
        HBox([controls["noise"], controls["outliers"], controls["threshold"]]),
        HBox([controls["trials"], controls["seed"]]),
        out,
    ]))
    return controls


def _sift_ransac_data(image, max_matches=160):
    if SIFT is None or match_descriptors is None:
        raise ImportError("scikit-image SIFT is not available")
    img = as_float_image(resize_image(image, scale=min(1, 360 / max(as_float_image(image).shape[:2]))))
    gray = rgb_to_gray(img)
    h, w = gray.shape
    H_true = make_demo_homography(w, h)
    warped = warp_image(img, H_true, output_shape=(h, w), fill_value=1)
    warped_gray = rgb_to_gray(warped)
    src_points, dst_points, keypoints_a, keypoints_b = sift_matches(gray, warped_gray, max_matches=max_matches, return_keypoints=True)
    return img, warped, src_points, dst_points, keypoints_a, keypoints_b, H_true


def _sift_pair_data(left_image, right_image, max_matches=160):
    if SIFT is None or match_descriptors is None:
        raise ImportError("scikit-image SIFT is not available")
    left = as_float_image(left_image)
    right = as_float_image(right_image)
    scale = min(1, 360 / max(left.shape[0], right.shape[0], left.shape[1], right.shape[1]))
    left = as_float_image(resize_image(left, scale=scale))
    right = as_float_image(resize_image(right, scale=scale))
    common_h = min(left.shape[0], right.shape[0])
    left = left[:common_h]
    right = right[:common_h]
    src_points, dst_points, keypoints_a, keypoints_b = sift_matches(
        rgb_to_gray(left),
        rgb_to_gray(right),
        max_matches=max_matches,
        return_keypoints=True,
    )
    return left, right, src_points, dst_points, keypoints_a, keypoints_b


def _homography_iteration_models(src_points, dst_points, threshold=4.0, trials=200, seed=0):
    src = np.asarray(src_points, dtype=float)
    dst = np.asarray(dst_points, dtype=float)
    rng = np.random.default_rng(seed)
    models = []
    for _ in range(int(trials)):
        sample = rng.choice(len(src), size=4, replace=False)
        try:
            H = estimate_homography(src[sample], dst[sample])
            projected = apply_homography(H, src)
            errors = np.linalg.norm(projected - dst, axis=1)
            inliers = errors < threshold
        except Exception:
            H = np.eye(3)
            projected = np.full_like(dst, np.nan)
            errors = np.full(len(src), np.inf)
            inliers = np.zeros(len(src), dtype=bool)
        models.append({"sample": sample, "H": H, "projected": projected, "errors": errors, "inliers": inliers, "count": int(inliers.sum())})
    return models


def _common_frame_canvases(left, right, H_left_to_common, H_right_to_common):
    left = as_float_image(left)
    right = as_float_image(right)
    left_h, left_w = rgb_to_gray(left).shape
    right_h, right_w = rgb_to_gray(right).shape

    left_corners = np.array([[0, 0], [left_w - 1, 0], [left_w - 1, left_h - 1], [0, left_h - 1]], dtype=float)
    right_corners = np.array([[0, 0], [right_w - 1, 0], [right_w - 1, right_h - 1], [0, right_h - 1]], dtype=float)
    warped_left_corners = apply_homography(H_left_to_common, left_corners)
    warped_right_corners = apply_homography(H_right_to_common, right_corners)
    all_corners = np.vstack([warped_left_corners, warped_right_corners])
    min_xy = np.floor(all_corners.min(axis=0))
    max_xy = np.ceil(all_corners.max(axis=0))
    out_w = int(max_xy[0] - min_xy[0] + 1)
    out_h = int(max_xy[1] - min_xy[1] + 1)
    shift = np.array([[1, 0, -min_xy[0]], [0, 1, -min_xy[1]], [0, 0, 1]], dtype=float)

    left_canvas = warp_image(left, shift @ H_left_to_common, output_shape=(out_h, out_w), fill_value=1)
    right_canvas = warp_image(right, shift @ H_right_to_common, output_shape=(out_h, out_w), fill_value=1)
    left_valid = warp_image(np.ones((left_h, left_w)), shift @ H_left_to_common, output_shape=(out_h, out_w), fill_value=0) > 0.5
    right_valid = warp_image(np.ones((right_h, right_w)), shift @ H_right_to_common, output_shape=(out_h, out_w), fill_value=0) > 0.5

    if left_canvas.ndim == 2:
        left_canvas = np.dstack([left_canvas, left_canvas, left_canvas])
    if right_canvas.ndim == 2:
        right_canvas = np.dstack([right_canvas, right_canvas, right_canvas])
    return left_canvas, right_canvas, left_valid, right_valid


def _common_frame_from_inliers(left, right, src_points, dst_points, inliers):
    if inliers.sum() < 4:
        inliers = np.ones(len(src_points), dtype=bool)
    left_inliers = src_points[inliers]
    right_inliers = dst_points[inliers]
    common_inliers = 0.5 * (left_inliers + right_inliers)
    H_left_to_common = estimate_homography(left_inliers, common_inliers)
    H_right_to_common = estimate_homography(right_inliers, common_inliers)
    return _common_frame_canvases(left, right, H_left_to_common, H_right_to_common)


def _compose_common_frame(left_canvas, right_canvas, left_valid, right_valid, seam_fraction=0.5):
    overlap = left_valid & right_valid
    out_w = left_canvas.shape[1]
    if np.any(overlap):
        overlap_x = np.where(overlap)[1]
        seam_x = overlap_x.min() + seam_fraction * (overlap_x.max() - overlap_x.min())
    else:
        seam_x = seam_fraction * out_w
    x = np.arange(out_w)[None, :]
    use_right = right_valid & (~left_valid | (overlap & (x >= seam_x)))
    shown = left_canvas.copy()
    shown[~left_valid & ~right_valid] = 1
    shown[use_right] = right_canvas[use_right]
    return shown


def _overlap_zoom(image, overlap, zoom_h=170, zoom_w=220):
    y0, y1, x0, x1 = _overlap_window(image.shape[:2], overlap, zoom_h=zoom_h, zoom_w=zoom_w)
    return image[y0:y1, x0:x1]


def _overlap_window(shape, overlap, zoom_h=170, zoom_w=220):
    if np.any(overlap):
        ys, xs = np.where(overlap)
        center_y = int(np.median(ys))
        center_x = int(np.median(xs))
    else:
        center_y = shape[0] // 2
        center_x = shape[1] // 2
    zoom_h = min(int(zoom_h), shape[0])
    zoom_w = min(int(zoom_w), shape[1])
    y0 = int(np.clip(center_y - zoom_h // 2, 0, shape[0] - zoom_h))
    x0 = int(np.clip(center_x - zoom_w // 2, 0, shape[1] - zoom_w))
    return y0, y0 + zoom_h, x0, x0 + zoom_w


def _draw_match_pair(ax, img, warped, src_points, dst_points, keypoints_a=None, keypoints_b=None, inliers=None, sample=None, max_lines=180):
    h, w = rgb_to_gray(img).shape
    canvas = np.ones((h, 2 * w, 3), dtype=float)
    canvas[:, :w] = img if img.ndim == 3 else np.dstack([img, img, img])
    canvas[:, w:] = warped if warped.ndim == 3 else np.dstack([warped, warped, warped])
    ax.imshow(canvas)
    ax.set_axis_off()
    if keypoints_a is not None and keypoints_b is not None:
        ax.scatter(keypoints_a[:, 0], keypoints_a[:, 1], s=11, facecolors="none", edgecolors="black", alpha=0.55, linewidths=0.55)
        ax.scatter(keypoints_b[:, 0] + w, keypoints_b[:, 1], s=11, facecolors="none", edgecolors="black", alpha=0.55, linewidths=0.55)
    if inliers is None:
        inliers = np.zeros(len(src_points), dtype=bool)
    sample_set = set(sample.tolist()) if sample is not None else set()
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(src_points[:max_lines], dst_points[:max_lines])):
        if i in sample_set:
            color = "tab:orange"
            alpha = 0.95
            linewidth = 1.6
        elif inliers[i]:
            color = "tab:blue"
            alpha = 0.45
            linewidth = 0.75
        else:
            color = "0.65"
            alpha = 0.0
            linewidth = 0.0
        if alpha > 0:
            ax.plot([x1, x2 + w], [y1, y2], color=color, linewidth=linewidth, alpha=alpha)
    if inliers.any():
        ax.scatter(src_points[inliers, 0], src_points[inliers, 1], s=24, color="tab:blue", edgecolor="white", linewidths=0.4, zorder=3)
        ax.scatter(dst_points[inliers, 0] + w, dst_points[inliers, 1], s=24, color="tab:blue", edgecolor="white", linewidths=0.4, zorder=3)
    if sample is not None:
        for i in sample:
            x1, y1 = src_points[i]
            x2, y2 = dst_points[i]
            ax.scatter([x1, x2 + w], [y1, y2], color="tab:orange", edgecolor="black", s=52, zorder=4)
    return w


def sift_ransac_iteration_widget(image):
    """Inspect individual RANSAC iterations for SIFT homography matches."""
    if SIFT is None or match_descriptors is None:
        print("Install scikit-image with SIFT support to run this cell.")
        return {}
    img, warped, src_all, dst_all, keypoints_a, keypoints_b, _ = _sift_ransac_data(image)

    controls = {
        "threshold": FloatSlider(min=1.0, max=12.0, step=0.5, value=4.0, description="threshold", readout_format=".1f", layout=Layout(width="300px")),
        "trials": IntSlider(min=20, max=500, step=20, value=200, description="trials", continuous_update=False, layout=Layout(width="300px")),
        "iteration": IntSlider(min=1, max=200, step=1, value=1, description="iteration", continuous_update=False, layout=Layout(width="320px")),
        "seed": IntSlider(min=0, max=20, step=1, value=0, description="seed", continuous_update=False, layout=Layout(width="220px")),
    }

    def draw(threshold, trials, iteration, seed):
        controls["iteration"].max = trials
        iteration = min(iteration, trials)
        if controls["iteration"].value != iteration:
            controls["iteration"].value = iteration
        models = _homography_iteration_models(src_all, dst_all, threshold=threshold, trials=trials, seed=seed)
        current = models[iteration - 1]
        fig, ax = plt.subplots(figsize=(8.8, 3.5))
        w = _draw_match_pair(ax, img, warped, src_all, dst_all, keypoints_a=keypoints_a, keypoints_b=keypoints_b, inliers=current["inliers"], sample=current["sample"])
        ax.set_title(f"iteration {iteration}: 4 sampled matches, {current['count']} inliers")
        plt.tight_layout()
        plt.show()

    out = interactive_output(draw, controls)
    display(VBox([HBox([controls["threshold"], controls["trials"], controls["iteration"]]), controls["seed"], out]))
    return controls


def sift_ransac_warp_widget(image, right_image=None):
    """Estimate a SIFT+RANSAC homography and show left/right reference-frame stitches."""
    if SIFT is None or match_descriptors is None:
        print("Install scikit-image with SIFT support to run this cell.")
        return {}
    if right_image is None:
        img, warped, src_all, dst_all, _, _, _ = _sift_ransac_data(image)
    else:
        img, warped, src_all, dst_all, _, _ = _sift_pair_data(image, right_image)
    warped_illumination = np.clip(warped * spatial_gain_field(warped.shape), 0, 1)

    controls = {
        "threshold": FloatSlider(min=1.0, max=12.0, step=0.5, value=4.0, description="threshold", readout_format=".1f", layout=Layout(width="300px")),
        "trials": IntSlider(min=20, max=500, step=20, value=200, description="trials", continuous_update=False, layout=Layout(width="300px")),
        "seed": IntSlider(min=0, max=20, step=1, value=0, description="seed", continuous_update=False, layout=Layout(width="220px")),
    }

    def draw(threshold, trials, seed):
        _, inliers = ransac_homography(src_all, dst_all, threshold=threshold, trials=trials, seed=seed)
        left_canvas, right_canvas, left_valid, right_valid = _common_frame_from_inliers(img, warped_illumination, src_all, dst_all, inliers)
        stitch = _compose_common_frame(left_canvas, right_canvas, left_valid, right_valid)
        overlap = left_valid & right_valid
        zoom = _overlap_zoom(stitch, overlap, zoom_h=170, zoom_w=220)

        fig = plt.figure(figsize=(9.2, 5.8), constrained_layout=True)
        grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.35])
        ax_left = fig.add_subplot(grid[0, 0])
        ax_zoom = fig.add_subplot(grid[0, 1])
        ax_right = fig.add_subplot(grid[0, 2])
        ax_panorama = fig.add_subplot(grid[1, :])

        _show(img, "Left source", ax_left)
        _show(zoom, "Zoom into overlap", ax_zoom)
        _show(warped_illumination, "Right source", ax_right)
        _show(stitch, f"Common-frame panorama ({inliers.sum()} inliers)", ax_panorama)
        plt.show()

    out = interactive_output(draw, controls)
    display(VBox([HBox([controls["threshold"], controls["trials"]]), controls["seed"], out]))
    return controls


def laplacian_stitch_blend_widget(image, right_image=None):
    """Blend a RANSAC-aligned image pair using a Laplacian pyramid."""
    if SIFT is None or match_descriptors is None:
        print("Install scikit-image with SIFT support to run this cell.")
        return {}
    if right_image is None:
        img, warped, src_all, dst_all, _, _, _ = _sift_ransac_data(image)
    else:
        img, warped, src_all, dst_all, _, _ = _sift_pair_data(image, right_image)
    warped_illumination = np.clip(warped * spatial_gain_field(warped.shape), 0, 1)
    _, inliers = ransac_homography(src_all, dst_all, threshold=4.0, trials=200, seed=0)
    left_canvas, right_canvas, left_valid, right_valid = _common_frame_from_inliers(img, warped_illumination, src_all, dst_all, inliers)
    overlap = left_valid & right_valid

    controls = {
        "levels": IntSlider(min=1, max=7, step=1, value=5, description="levels", continuous_update=False, layout=Layout(width="230px")),
    }

    def draw(levels):
        right = right_canvas
        y0, y1, x0, x1 = _overlap_window(left_canvas.shape[:2], overlap, zoom_h=170, zoom_w=220)
        left_zoom = left_canvas[y0:y1, x0:x1]
        right_zoom = right[y0:y1, x0:x1]
        mask_zoom = np.ones(left_zoom.shape[:2], dtype=float)
        mask_zoom[:, mask_zoom.shape[1] // 2 :] = 0.0

        mask_pyr = gaussian_pyramid(mask_zoom, levels=levels, sigma=1.0)
        multiscale_zoom = laplacian_blend(left_zoom, right_zoom, mask_zoom, levels=levels, sigma=1.0)
        upsampled_masks = upsample_pyramid_to_shape(mask_pyr, mask_zoom.shape)

        max_display_levels = controls["levels"].max
        fig = plt.figure(figsize=(10.8, 5.8), constrained_layout=True)
        grid = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0])
        top = grid[0].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.04)
        bottom = grid[1].subgridspec(1, max_display_levels, wspace=0.04)

        top_axes = [fig.add_subplot(top[0, i]) for i in range(2)]
        _show(multiscale_zoom, "Multi-scale blend", top_axes[0])
        mask_mosaic = pyramid_mosaic(mask_pyr, offset=0.0)
        top_axes[1].imshow(mask_mosaic, cmap="gray", vmin=0, vmax=1, aspect="auto")
        top_axes[1].set_title("Mask pyramid")
        top_axes[1].set_xticks([])
        top_axes[1].set_yticks([])
        for spine in top_axes[1].spines.values():
            spine.set_visible(True)
            spine.set_color("0.25")
            spine.set_linewidth(1.0)

        for i in range(max_display_levels):
            ax_level = fig.add_subplot(bottom[0, i])
            if i < len(upsampled_masks):
                ax_level.imshow(upsampled_masks[i], cmap="gray", vmin=0, vmax=1)
                ax_level.set_title(f"Mask level {i}")
                ax_level.set_xticks([])
                ax_level.set_yticks([])
                for spine in ax_level.spines.values():
                    spine.set_visible(True)
                    spine.set_color("0.25")
                    spine.set_linewidth(1.0)
            else:
                ax_level.set_axis_off()
        plt.show()

    out = interactive_output(draw, controls)
    display(VBox([controls["levels"], out]))
    return controls
