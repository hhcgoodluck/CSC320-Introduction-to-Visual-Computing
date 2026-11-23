"""Reusable vector representation, matching, and PCA helpers for CSC320 Notebook 4."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from ipywidgets import Button, Checkbox, Dropdown, FloatSlider, HBox, IntSlider, Layout, VBox, interactive_output

from image_utils import as_float_image, rgb_to_gray, resize_image, show_image as _show


def flatten_patch(patch):
    """Convert an image patch to a 1D vector."""
    return as_float_image(patch).reshape(-1)


def normalize_vector(vector, eps=1e-8):
    """Return a zero-mean unit-length vector."""
    v = np.asarray(vector, dtype=float)
    centered = v - v.mean()
    return centered / max(np.linalg.norm(centered), eps)


def extract_patch(image, center, size):
    """Extract a square patch centered at (x, y)."""
    img = as_float_image(image)
    size = int(size) + (int(size) % 2 == 0)
    radius = size // 2
    x, y = map(int, center)
    pad_width = ((radius, radius), (radius, radius)) if img.ndim == 2 else ((radius, radius), (radius, radius), (0, 0))
    padded = np.pad(img, pad_width, mode="reflect")
    yp = y + radius
    xp = x + radius
    return padded[yp - radius : yp + radius + 1, xp - radius : xp + radius + 1]


def sliding_patches(image, size, step=4):
    """Extract vectorized square patches on a regular grid."""
    img = rgb_to_gray(image)
    size = int(size) + (int(size) % 2 == 0)
    radius = size // 2
    ys = np.arange(radius, img.shape[0] - radius, step)
    xs = np.arange(radius, img.shape[1] - radius, step)
    patches = []
    centers = []
    for y in ys:
        for x in xs:
            patches.append(flatten_patch(img[y - radius : y + radius + 1, x - radius : x + radius + 1]))
            centers.append((x, y))
    return np.asarray(patches), np.asarray(centers)


def match_template(image, template, metric="ncc", step=3):
    """Match a template over an image using SSD or normalized cross-correlation."""
    img = rgb_to_gray(image)
    tmpl = rgb_to_gray(template)
    size = tmpl.shape[0]
    patches, centers = sliding_patches(img, size=size, step=step)
    t = flatten_patch(tmpl)
    if metric == "ssd":
        scores = -np.sum((patches - t) ** 2, axis=1)
    else:
        t_norm = normalize_vector(t)
        p_norm = np.asarray([normalize_vector(p) for p in patches])
        scores = p_norm @ t_norm
    score_map = np.full(img.shape, np.nan)
    for (x, y), score in zip(centers, scores):
        score_map[y, x] = score
    return score_map, centers, scores


def top_matches(centers, scores, count=8, min_distance=10, exclude_center=None):
    """Return high-scoring match centers with simple non-maximum spacing."""
    order = np.argsort(scores)[::-1]
    chosen = []
    excluded = None if exclude_center is None else np.asarray(exclude_center)
    for idx in order:
        center = centers[idx]
        if excluded is not None and np.linalg.norm(center - excluded) < min_distance:
            continue
        if all(np.linalg.norm(center - np.asarray(other)) >= min_distance for other in chosen):
            chosen.append(tuple(center))
        if len(chosen) == count:
            break
    return chosen


def pca_fit(data):
    """Fit PCA with SVD.

    Parameters
    ----------
    data : ndarray, shape (N, D)
        Rows are vector observations.

    Returns
    -------
    mean, components, variances : tuple[ndarray, ndarray, ndarray]
        Mean vector, principal directions as rows, and component variances.
    """
    x = np.asarray(data, dtype=float)
    mean = x.mean(axis=0)
    centered = x - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    variances = s**2 / max(len(x) - 1, 1)
    return mean, vt, variances


def pca_project(data, mean, components, k):
    """Project vectors onto the first k PCA components."""
    return (np.asarray(data) - mean) @ components[:k].T


def pca_reconstruct(coefficients, mean, components, k):
    """Reconstruct vectors from the first k PCA coefficients."""
    return np.asarray(coefficients)[..., :k] @ components[:k] + mean


def pca_2d_direction_widget():
    """Rotate a 2D projection direction and inspect projected variance."""
    rng = np.random.default_rng(4)
    base = rng.normal(size=(180, 2))
    diagonal_theta = np.deg2rad(35)
    diagonal_rotation = np.array(
        [
            [np.cos(diagonal_theta), -np.sin(diagonal_theta)],
            [np.sin(diagonal_theta), np.cos(diagonal_theta)],
        ]
    )
    t = rng.uniform(-2.8, 2.8, size=180)
    wave_y = 0.45 * np.sin(1.4 * t) + 0.22 * np.sin(2.7 * t) + 0.18 * t + rng.normal(0, 0.18, size=t.shape)
    wave_y = np.where(wave_y > 0, 1.45 * wave_y, 0.75 * wave_y)
    wavy = np.stack([t, wave_y], axis=1)
    wave_theta = np.deg2rad(-28)
    wave_rotation = np.array(
        [
            [np.cos(wave_theta), -np.sin(wave_theta)],
            [np.sin(wave_theta), np.cos(wave_theta)],
        ]
    )
    wavy = wavy @ wave_rotation.T
    datasets = {
        "diagonal cloud": base @ np.diag([2.0, 0.45]) @ diagonal_rotation.T,
        "round cloud": base @ np.array([[1.0, 0.0], [0.0, 1.0]]).T,
        "wavy shape": wavy,
    }
    controls = {
        "dataset": Dropdown(options=list(datasets), value="diagonal cloud", description="data"),
        "angle": FloatSlider(min=0, max=180, step=1, value=25, description="angle"),
    }

    def draw(dataset, angle):
        points = datasets[dataset]
        centered = points - points.mean(axis=0)
        theta = np.deg2rad(angle)
        direction = np.array([np.cos(theta), np.sin(theta)])
        projected_coordinate = centered @ direction
        projected_points = points.mean(axis=0) + projected_coordinate[:, None] * direction[None, :]
        variance = np.var(projected_coordinate)
        _, _, variances = pca_fit(points)
        best_variance = max(variances[0], 1e-9)

        with plt.ioff():
            fig = plt.figure(figsize=(7.4, 3.5))
        ax_data = fig.add_axes([0.08, 0.16, 0.42, 0.74])
        ax_projection = fig.add_axes([0.58, 0.16, 0.34, 0.74])
        ax_data.scatter(points[:, 0], points[:, 1], s=16, color="0.35", alpha=0.7)
        for point, projected in zip(points[::5], projected_points[::5]):
            ax_data.plot([point[0], projected[0]], [point[1], projected[1]], color="0.75", linewidth=0.6)
        extent = 3.2
        mean = points.mean(axis=0)
        line = np.array([mean - extent * direction, mean + extent * direction])
        ax_data.plot(line[:, 0], line[:, 1], color="tab:red", linewidth=2)
        ax_data.scatter(projected_points[:, 0], projected_points[:, 1], s=10, color="tab:red", alpha=0.55)
        ax_data.set_title("2D vectors and projection")
        ax_data.set_aspect("equal", adjustable="box")
        ax_data.set_xlim(-3.5, 3.5)
        ax_data.set_ylim(-3.5, 3.5)
        ax_data.grid(True, alpha=0.25)

        ax_projection.scatter(projected_coordinate, np.zeros_like(projected_coordinate), s=16, color="tab:red", alpha=0.65)
        ax_projection.axhline(0, color="0.35", linewidth=1)
        ax_projection.set_xlim(-3.5, 3.5)
        ax_projection.set_ylim(-0.6, 0.6)
        ax_projection.set_yticks([])
        ax_projection.set_xlabel("coordinate along chosen direction")
        ax_projection.set_title(f"variance = {variance:.2f}")
        ax_projection.grid(True, axis="x", alpha=0.25)
        display(fig)
        plt.close(fig)

    out = interactive_output(draw, controls)
    display(HBox([controls["dataset"], controls["angle"]]), out)
    return controls


def three_pixel_vector_widget(image):
    """Click a three-pixel horizontal patch and view it as a vector in 3D."""
    natural_img = rgb_to_gray(resize_image(image, scale=min(1, 520 / max(as_float_image(image).shape[:2]))))
    rng = np.random.default_rng(0)
    noise_img = rng.random(natural_img.shape)
    h, w = natural_img.shape
    state = {"x": w // 2, "y": h // 2, "history": [], "dragging": False}
    controls = {
        "source": Dropdown(options=["tiger", "white noise"], value="tiger", description="source"),
        "show_history": Checkbox(value=True, description="history"),
        "reset_history": Button(description="reset history", layout=Layout(width="120px")),
        "left": Button(description="left", layout=Layout(width="58px")),
        "right": Button(description="right", layout=Layout(width="58px")),
        "up": Button(description="up", layout=Layout(width="58px")),
        "down": Button(description="down", layout=Layout(width="58px")),
    }
    fig = plt.figure(figsize=(7.8, 6.2))
    ax_image = fig.add_axes([0.06, 0.52, 0.88, 0.4])
    ax_pixels = fig.add_axes([0.17, 0.27, 0.24, 0.11])
    ax_vector = fig.add_axes([0.40, 0.08, 0.50, 0.38], projection="3d")

    def active_image():
        return natural_img if controls["source"].value == "tiger" else noise_img

    def current_vector():
        x = int(np.clip(state["x"], 1, w - 2))
        y = int(np.clip(state["y"], 0, h - 1))
        return active_image()[y, x - 1 : x + 2]

    def render():
        state["x"] = int(np.clip(state["x"], 1, w - 2))
        state["y"] = int(np.clip(state["y"], 0, h - 1))
        x = state["x"]
        y = state["y"]
        values = current_vector()
        if not state["history"] or np.linalg.norm(values - state["history"][-1]) > 1e-6:
            state["history"].append(values.copy())
            state["history"] = state["history"][-80:]

        for ax in (ax_image, ax_pixels, ax_vector):
            ax.clear()
        _show(active_image(), "Click a center pixel", ax_image, cmap="gray", vmin=0, vmax=1)
        ax_image.scatter([x - 1, x, x + 1], [y, y, y], color=["tab:orange", "tab:red", "tab:orange"], s=[35, 45, 35])
        ax_image.plot([x - 1, x + 1], [y, y], color="tab:red", linewidth=1.5)

        ax_pixels.imshow(values[None, :], cmap="gray", vmin=0, vmax=1, aspect="equal")
        ax_pixels.set_title("3 pixels")
        ax_pixels.set_xticks([0, 1, 2])
        ax_pixels.set_xticklabels(["left", "center", "right"])
        ax_pixels.set_yticks([])

        if controls["show_history"].value and state["history"]:
            history = np.asarray(state["history"])
            ax_vector.scatter(history[:, 0], history[:, 1], history[:, 2], color="0.7", s=12, alpha=0.55)
        ax_vector.quiver(0, 0, 0, values[0], values[1], values[2], color="tab:red", linewidth=2, arrow_length_ratio=0.08)
        ax_vector.scatter([values[0]], [values[1]], [values[2]], color="tab:red", s=45)
        ax_vector.plot([0, 1], [0, 1], [0, 1], color="0.65", linestyle="--", linewidth=1)
        ax_vector.set_title("Vector in 3D")
        ax_vector.set_xlabel("left")
        ax_vector.set_ylabel("center")
        ax_vector.set_zlabel("right")
        ax_vector.set_xlim(0, 1)
        ax_vector.set_ylim(0, 1)
        ax_vector.set_zlim(0, 1)
        vector_text = f"v=[{values[0]:.2f}, {values[1]:.2f}, {values[2]:.2f}]"
        ax_vector.text(values[0], values[1], min(1, values[2] + 0.08), vector_text, color="tab:red", fontsize=9)
        fig.canvas.draw_idle()

    def onclick(event):
        if event.inaxes is ax_image and event.xdata is not None and event.ydata is not None:
            state["dragging"] = True
            state["x"] = int(round(event.xdata))
            state["y"] = int(round(event.ydata))
            render()

    def onmove(event):
        if state["dragging"] and event.inaxes is ax_image and event.xdata is not None and event.ydata is not None:
            state["x"] = int(round(event.xdata))
            state["y"] = int(round(event.ydata))
            render()

    def onrelease(event):
        state["dragging"] = False

    def move(dx, dy):
        state["x"] = int(np.clip(state["x"] + dx, 1, w - 2))
        state["y"] = int(np.clip(state["y"] + dy, 0, h - 1))
        render()

    def onkey(event):
        steps = {
            "left": (-1, 0),
            "right": (1, 0),
            "up": (0, -1),
            "down": (0, 1),
        }
        if event.key in steps:
            move(*steps[event.key])

    def reset_history(_):
        state["history"] = []
        render()

    def change_source(change):
        state["history"] = []
        render()

    fig.canvas.mpl_connect("button_press_event", onclick)
    fig.canvas.mpl_connect("motion_notify_event", onmove)
    fig.canvas.mpl_connect("button_release_event", onrelease)
    fig.canvas.mpl_connect("key_press_event", onkey)
    controls["source"].observe(change_source, names="value")
    controls["show_history"].observe(lambda change: render(), names="value")
    controls["reset_history"].on_click(reset_history)
    controls["left"].on_click(lambda _: move(-1, 0))
    controls["right"].on_click(lambda _: move(1, 0))
    controls["up"].on_click(lambda _: move(0, -1))
    controls["down"].on_click(lambda _: move(0, 1))
    render()
    display(
        VBox(
            [
                HBox([controls["source"], controls["show_history"], controls["reset_history"]]),
                HBox([controls["left"], controls["right"], controls["up"], controls["down"]]),
            ]
        )
    )
    return controls


def patch_matching_widget(image):
    """Click a template patch and compare SSD to normalized cross-correlation."""
    img = rgb_to_gray(resize_image(image, scale=min(1, 320 / max(as_float_image(image).shape[:2]))))
    h, w = img.shape
    state = {
        "x": w // 2,
        "y": h // 2,
        "selected_match": None,
        "matches": [],
        "colorbar": None,
        "cache_key": None,
        "score_map": None,
        "centers": None,
        "scores": None,
    }
    controls = {
        "size": IntSlider(min=9, max=41, step=2, value=21, description="patch", continuous_update=False),
        "metric": Dropdown(options=["ssd", "ncc"], value="ssd", description="metric"),
        "matches": IntSlider(min=1, max=12, step=1, value=6, description="matches", continuous_update=False),
    }
    fig, (ax_img, ax_patch, ax_score) = plt.subplots(1, 3, figsize=(8.4, 3.2), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})
    fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.17, wspace=0.12)

    def render():
        if state["colorbar"] is not None:
            state["colorbar"].remove()
            state["colorbar"] = None
        x = state["x"]
        y = state["y"]
        size = controls["size"].value
        metric = controls["metric"].value
        patch = extract_patch(img, (x, y), size)
        cache_key = (x, y, size, metric)
        if state["cache_key"] != cache_key:
            score_map, centers, scores = match_template(img, patch, metric=metric, step=1)
            state["cache_key"] = cache_key
            state["score_map"] = score_map
            state["centers"] = centers
            state["scores"] = scores
        else:
            score_map = state["score_map"]
            centers = state["centers"]
            scores = state["scores"]
        matches = top_matches(centers, scores, count=controls["matches"].value, min_distance=size, exclude_center=(x, y))
        state["matches"] = matches
        if state["selected_match"] not in matches:
            state["selected_match"] = None
        for ax in (ax_img, ax_patch, ax_score):
            ax.clear()
        radius = size // 2
        _show(img, "Click a template; magenta = top matches", ax_img, cmap="gray", vmin=0, vmax=1)
        ax_img.add_patch(plt.Rectangle((x - radius, y - radius), size, size, fill=False, color="yellow", linewidth=2))
        for mx, my in matches:
            color = "cyan" if state["selected_match"] == (mx, my) else "magenta"
            linewidth = 2.4 if state["selected_match"] == (mx, my) else 1.8
            ax_img.add_patch(plt.Rectangle((mx - radius, my - radius), size, size, fill=False, color=color, linewidth=linewidth))

        if state["selected_match"] is None:
            _show(patch, "Template patch", ax_patch, cmap="gray", vmin=0, vmax=1)
        else:
            match_patch = extract_patch(img, state["selected_match"], size)
            gap = np.ones((size, max(1, size // 8)))
            comparison = np.concatenate([patch, gap, match_patch], axis=1)
            ax_patch.imshow(comparison, cmap="gray", vmin=0, vmax=1)
            ax_patch.set_title("Template | clicked match")
            ax_patch.set_axis_off()

        shown = np.ma.masked_invalid(score_map)
        im = ax_score.imshow(shown, cmap="magma")
        ax_score.set_title(f"{metric.upper()} score")
        ax_score.set_axis_off()
        state["colorbar"] = fig.colorbar(im, ax=ax_score, orientation="horizontal", fraction=0.08, pad=0.05)
        state["colorbar"].set_label("score value; magenta boxes are top matches")
        fig.canvas.draw_idle()

    def onclick(event):
        if event.inaxes is ax_img and event.xdata is not None and event.ydata is not None:
            click = np.array([event.xdata, event.ydata])
            size = controls["size"].value
            radius = size // 2
            match = None
            for mx, my in state["matches"]:
                if abs(event.xdata - mx) <= radius and abs(event.ydata - my) <= radius:
                    match = (mx, my)
                    break
            if match is not None:
                state["selected_match"] = match
            else:
                state["x"] = int(np.clip(round(click[0]), 0, w - 1))
                state["y"] = int(np.clip(round(click[1]), 0, h - 1))
                state["selected_match"] = None
            render()

    fig.canvas.mpl_connect("button_press_event", onclick)
    for control in controls.values():
        control.observe(lambda change: render(), names="value")
    render()
    display(VBox(list(controls.values())))
    return controls


def pca_patch_widget(image):
    """Click an image patch and inspect it in learned PCA coordinates."""
    img = rgb_to_gray(resize_image(image, scale=min(1, 320 / max(as_float_image(image).shape[:2]))))
    h, w = img.shape
    state = {"x": w // 2, "y": h // 2, "cache_size": None, "pca": None}
    controls = {
        "size": IntSlider(min=5, max=31, step=2, value=17, description="patch", continuous_update=False),
        "components": IntSlider(min=1, max=16, step=1, value=3, description="k", continuous_update=False),
    }
    fig = plt.figure(figsize=(8.4, 5.2))
    ax_img = fig.add_axes([0.05, 0.54, 0.28, 0.36])
    ax_patch = fig.add_axes([0.40, 0.60, 0.16, 0.24])
    ax_recon = fig.add_axes([0.66, 0.60, 0.16, 0.24])
    ax_basis = fig.add_axes([0.05, 0.08, 0.88, 0.34])

    def compute_pca(size):
        if state["cache_size"] == size and state["pca"] is not None:
            return state["pca"]
        step = max(3, size // 3)
        patches, centers = sliding_patches(img, size=size, step=step)
        rng = np.random.default_rng(1)
        if len(patches) > 1500:
            chosen = rng.choice(len(patches), size=1500, replace=False)
            patches = patches[chosen]
            centers = centers[chosen]
        mean, components, variances = pca_fit(patches)
        state["cache_size"] = size
        state["pca"] = (patches, centers, mean, components, variances)
        return state["pca"]

    def basis_mosaic(components, k, size):
        shown = components[:k].reshape(k, size, size)
        limit = max(np.max(np.abs(shown)), 1e-9)
        shown = shown / limit
        cols = 8
        rows = 2
        gap = 2
        mosaic = np.full((rows * size + (rows - 1) * gap, cols * size + (cols - 1) * gap), np.nan)
        for i, comp in enumerate(shown):
            row = i // cols
            col = i % cols
            y0 = row * (size + gap)
            x0 = col * (size + gap)
            mosaic[y0 : y0 + size, x0 : x0 + size] = comp
        return mosaic

    def render():
        size = controls["size"].value
        k = controls["components"].value
        radius = size // 2
        state["x"] = int(np.clip(state["x"], 0, w - 1))
        state["y"] = int(np.clip(state["y"], 0, h - 1))
        x = state["x"]
        y = state["y"]
        patches, centers, mean, components, variances = compute_pca(size)
        patch = flatten_patch(extract_patch(img, (x, y), size))
        coeff = pca_project(patch[None, :], mean, components, k=k)
        recon = np.clip(pca_reconstruct(coeff, mean, components, k=k)[0], 0, 1)

        for ax in (ax_img, ax_patch, ax_recon, ax_basis):
            ax.clear()
        _show(img, "Click a patch", ax_img, cmap="gray", vmin=0, vmax=1)
        ax_img.add_patch(plt.Rectangle((x - radius, y - radius), size, size, fill=False, color="yellow", linewidth=2))
        _show(patch.reshape(size, size), "Selected patch", ax_patch, cmap="gray", vmin=0, vmax=1)
        _show(recon.reshape(size, size), f"{k}-component reconstruction", ax_recon, cmap="gray", vmin=0, vmax=1)

        mosaic = basis_mosaic(components, k, size)
        ax_basis.imshow(mosaic, cmap="coolwarm", vmin=-1, vmax=1)
        ax_basis.set_title(f"First {k} PCA directions")
        ax_basis.set_axis_off()
        fig.canvas.draw()

    def onclick(event):
        if event.inaxes is ax_img and event.xdata is not None and event.ydata is not None:
            state["x"] = int(round(event.xdata))
            state["y"] = int(round(event.ydata))
            render()

    fig.canvas.mpl_connect("button_press_event", onclick)
    for control in controls.values():
        control.observe(lambda change: render(), names="value")
    render()
    display(HBox([controls["size"], controls["components"]]))
    return controls


def pca_denoising_widget(image):
    """Click an image patch, add noise, and reconstruct with a PCA basis."""
    img = rgb_to_gray(resize_image(image, scale=min(1, 320 / max(as_float_image(image).shape[:2]))))
    h, w = img.shape
    state = {"x": w // 2, "y": h // 2, "cache_size": None, "pca": None}
    controls = {
        "size": IntSlider(min=5, max=31, step=2, value=17, description="patch", continuous_update=False),
        "noise": FloatSlider(min=0, max=0.6, step=0.02, value=0.18, description="noise", readout_format=".2f"),
        "components": IntSlider(min=1, max=16, step=1, value=5, description="k", continuous_update=False),
    }
    fig = plt.figure(figsize=(8.4, 5.2))
    ax_img = fig.add_axes([0.05, 0.54, 0.28, 0.36])
    ax_clean = fig.add_axes([0.37, 0.60, 0.15, 0.24])
    ax_noisy = fig.add_axes([0.58, 0.60, 0.15, 0.24])
    ax_recon = fig.add_axes([0.78, 0.60, 0.15, 0.24])
    ax_basis = fig.add_axes([0.05, 0.08, 0.88, 0.34])

    def compute_pca(size):
        if state["cache_size"] == size and state["pca"] is not None:
            return state["pca"]
        step = max(3, size // 3)
        patches, centers = sliding_patches(img, size=size, step=step)
        rng = np.random.default_rng(2)
        if len(patches) > 1500:
            chosen = rng.choice(len(patches), size=1500, replace=False)
            patches = patches[chosen]
            centers = centers[chosen]
        mean, components, variances = pca_fit(patches)
        state["cache_size"] = size
        state["pca"] = (patches, centers, mean, components, variances)
        return state["pca"]

    def basis_mosaic(components, k, size):
        shown = components[:k].reshape(k, size, size)
        limit = max(np.max(np.abs(shown)), 1e-9)
        shown = shown / limit
        cols = 8
        rows = 2
        gap = 2
        mosaic = np.full((rows * size + (rows - 1) * gap, cols * size + (cols - 1) * gap), np.nan)
        for i, comp in enumerate(shown):
            row = i // cols
            col = i % cols
            y0 = row * (size + gap)
            x0 = col * (size + gap)
            mosaic[y0 : y0 + size, x0 : x0 + size] = comp
        return mosaic

    def render():
        size = controls["size"].value
        noise = controls["noise"].value
        k = controls["components"].value
        radius = size // 2
        state["x"] = int(np.clip(state["x"], 0, w - 1))
        state["y"] = int(np.clip(state["y"], 0, h - 1))
        x = state["x"]
        y = state["y"]
        patches, centers, mean, components, variances = compute_pca(size)
        clean = flatten_patch(extract_patch(img, (x, y), size))
        seed = (1000 + x * 73856093 + y * 19349663 + size * 83492791) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        noisy = np.clip(clean + rng.normal(0, noise, size=clean.shape), 0, 1)
        coeff = pca_project(noisy[None, :], mean, components, k=k)
        recon = np.clip(pca_reconstruct(coeff, mean, components, k=k)[0], 0, 1)

        for ax in (ax_img, ax_clean, ax_noisy, ax_recon, ax_basis):
            ax.clear()
        _show(img, "Click a patch", ax_img, cmap="gray", vmin=0, vmax=1)
        ax_img.add_patch(plt.Rectangle((x - radius, y - radius), size, size, fill=False, color="yellow", linewidth=2))
        _show(clean.reshape(size, size), "Clean", ax_clean, cmap="gray", vmin=0, vmax=1)
        _show(noisy.reshape(size, size), "Noisy", ax_noisy, cmap="gray", vmin=0, vmax=1)
        _show(recon.reshape(size, size), "Reconstruction", ax_recon, cmap="gray", vmin=0, vmax=1)

        mosaic = basis_mosaic(components, k, size)
        ax_basis.imshow(mosaic, cmap="coolwarm", vmin=-1, vmax=1)
        ax_basis.set_title(f"First {k} PCA directions")
        ax_basis.set_axis_off()
        fig.canvas.draw()

    def onclick(event):
        if event.inaxes is ax_img and event.xdata is not None and event.ydata is not None:
            state["x"] = int(round(event.xdata))
            state["y"] = int(round(event.ydata))
            render()

    fig.canvas.mpl_connect("button_press_event", onclick)
    for control in controls.values():
        control.observe(lambda change: render(), names="value")
    render()
    display(HBox([controls["size"], controls["noise"], controls["components"]]))
    return controls


def pca_template_matching_widget(image):
    """Compare template matching in raw pixels and PCA coefficients."""
    img = rgb_to_gray(resize_image(image, scale=min(1, 280 / max(as_float_image(image).shape[:2]))))
    h, w = img.shape
    state = {"x": w // 2, "y": h // 2, "cache_size": None, "pca": None}
    slider_layout = Layout(width="260px")
    controls = {
        "size": IntSlider(min=5, max=31, step=2, value=17, description="patch", continuous_update=False, layout=slider_layout),
        "noise": FloatSlider(min=0, max=0.6, step=0.02, value=0.18, description="noise", readout_format=".2f", layout=slider_layout),
        "components": IntSlider(min=1, max=16, step=1, value=5, description="k", continuous_update=False, layout=slider_layout),
        "matches": IntSlider(min=1, max=8, step=1, value=4, description="matches", continuous_update=False, layout=slider_layout),
    }
    fig = plt.figure(figsize=(7.7, 4.8))
    ax_img = fig.add_axes([0.04, 0.48, 0.38, 0.43])
    ax_template = fig.add_axes([0.46, 0.59, 0.13, 0.24])
    ax_raw = fig.add_axes([0.60, 0.59, 0.13, 0.24])
    ax_pca = fig.add_axes([0.74, 0.59, 0.13, 0.24])
    ax_basis = fig.add_axes([0.04, 0.08, 0.90, 0.32])
    fig.text(0.46, 0.88, "yellow: template   magenta: raw   cyan: PCA", fontsize=9)

    def compute_pca(size):
        if state["cache_size"] == size and state["pca"] is not None:
            return state["pca"]
        patches, centers = sliding_patches(img, size=size, step=2)
        rng = np.random.default_rng(3)
        fit_patches = patches
        if len(fit_patches) > 1500:
            fit_patches = fit_patches[rng.choice(len(fit_patches), size=1500, replace=False)]
        mean, components, variances = pca_fit(fit_patches)
        state["cache_size"] = size
        state["pca"] = (patches, centers, mean, components, variances)
        return state["pca"]

    def basis_mosaic(components, k, size):
        shown = components[:k].reshape(k, size, size)
        limit = max(np.max(np.abs(shown)), 1e-9)
        shown = shown / limit
        cols = 8
        rows = 2
        gap = 2
        mosaic = np.full((rows * size + (rows - 1) * gap, cols * size + (cols - 1) * gap), np.nan)
        for i, comp in enumerate(shown):
            row = i // cols
            col = i % cols
            y0 = row * (size + gap)
            x0 = col * (size + gap)
            mosaic[y0 : y0 + size, x0 : x0 + size] = comp
        return mosaic

    def render():
        size = controls["size"].value
        noise = controls["noise"].value
        k = controls["components"].value
        count = controls["matches"].value
        radius = size // 2
        state["x"] = int(np.clip(state["x"], 0, w - 1))
        state["y"] = int(np.clip(state["y"], 0, h - 1))
        x = state["x"]
        y = state["y"]
        patches, centers, mean, components, variances = compute_pca(size)
        clean_template = flatten_patch(extract_patch(img, (x, y), size))
        seed = (3000 + x * 73856093 + y * 19349663 + size * 83492791) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        noisy_template = np.clip(clean_template + rng.normal(0, noise, size=clean_template.shape), 0, 1)

        raw_scores = -np.sum((patches - noisy_template) ** 2, axis=1)
        raw_matches = top_matches(centers, raw_scores, count=count, min_distance=size, exclude_center=(x, y))

        patch_coefficients = (patches - mean) @ components[:k].T
        template_coefficients = (noisy_template - mean) @ components[:k].T
        pca_scores = -np.sum((patch_coefficients - template_coefficients) ** 2, axis=1)
        pca_matches = top_matches(centers, pca_scores, count=count, min_distance=size, exclude_center=(x, y))

        for ax in (ax_img, ax_template, ax_raw, ax_pca, ax_basis):
            ax.clear()
        _show(img, "Noisy template: raw pixels vs PCA", ax_img, cmap="gray", vmin=0, vmax=1)
        ax_img.add_patch(plt.Rectangle((x - radius, y - radius), size, size, fill=False, color="yellow", linewidth=2))
        for mx, my in raw_matches:
            ax_img.add_patch(plt.Rectangle((mx - radius, my - radius), size, size, fill=False, color="magenta", linewidth=2.0))
        for mx, my in pca_matches:
            inset = 2
            ax_img.add_patch(
                plt.Rectangle(
                    (mx - radius + inset, my - radius + inset),
                    max(1, size - 2 * inset),
                    max(1, size - 2 * inset),
                    fill=False,
                    color="cyan",
                    linewidth=1.8,
                )
            )

        _show(noisy_template.reshape(size, size), "Noisy template", ax_template, cmap="gray", vmin=0, vmax=1)
        raw_patch = extract_patch(img, raw_matches[0], size) if raw_matches else np.zeros((size, size))
        pca_patch = extract_patch(img, pca_matches[0], size) if pca_matches else np.zeros((size, size))
        _show(raw_patch, "Best raw", ax_raw, cmap="gray", vmin=0, vmax=1)
        _show(pca_patch, "Best PCA", ax_pca, cmap="gray", vmin=0, vmax=1)

        mosaic = basis_mosaic(components, k, size)
        ax_basis.imshow(mosaic, cmap="coolwarm", vmin=-1, vmax=1)
        ax_basis.set_title(f"First {k} PCA directions used for matching")
        ax_basis.set_axis_off()
        fig.canvas.draw()

    def onclick(event):
        if event.inaxes is ax_img and event.xdata is not None and event.ydata is not None:
            state["x"] = int(round(event.xdata))
            state["y"] = int(round(event.ydata))
            render()

    fig.canvas.mpl_connect("button_press_event", onclick)
    for control in controls.values():
        control.observe(lambda change: render(), names="value")
    render()
    display(VBox([HBox([controls["size"], controls["noise"]]), HBox([controls["components"], controls["matches"]])]))
    return controls
