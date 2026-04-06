# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.21.1",
#     "numpy>=2.1.3",
#     "opencv-python>=4.8.0",
#     "Pillow>=10.0.0",
#     "scikit-image>=0.26.0",
# ]
# ///

import marimo

__generated_with = "0.22.4"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np
    import cv2
    from PIL import Image
    from PIL import ImageOps
    import io


@app.cell
def _():
    file_area = mo.ui.file(kind="area", multiple=True)

    mo.vstack([file_area])
    return (file_area,)


@app.cell
def _(file_area):
    if len(file_area.value) > 0:
        mo.output.append(mo.md(f"you've uploaded {len(file_area.value)} files"))
        _io_streams = [io.BytesIO(el.contents) for el in file_area.value]
        pil_imgs_raw = [Image.open(el).convert("RGB") for el in _io_streams]
        np_imgs_raw = [np.array(el) for el in pil_imgs_raw]
    return (pil_imgs_raw,)


@app.cell
def _(pil_imgs_raw):
    # Crop and resize


    def crop_and_resize(img: Image, target_size=(400, 400)):

        w, h = img.size
        min_dim = min(h, w)

        if min_dim < target_size[0]:
            raise ValueError(
                f"Image is too small ({w}x{h}) to crop to "
                f"{target_size[0]}x{target_size[1]}."
            )

        left = (w - min_dim) / 2
        top = (h - min_dim) / 2
        right = (w + min_dim) / 2
        bottom = (h + min_dim) / 2

        cropped_img = img.crop((left, top, right, bottom))
        resized_img = cropped_img.resize(target_size, Image.Resampling.LANCZOS)

        return resized_img


    pil_imgs_cropped = [crop_and_resize(el) for el in pil_imgs_raw]
    return (pil_imgs_cropped,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Project into 1 channel
    """)
    return


@app.cell
def _(pil_imgs_cropped):
    mo.hstack(
        [
            mo.image(src=el, caption=f"original [{i}]")
            for (i, el) in enumerate(pil_imgs_cropped)
        ]
    )
    return


@app.cell
def _():
    _channel_options = {
        "Red": "R",
        "Green": "G",
        "Blue": "B",
        "Grayscale": "L",  # 'L' is the standard PIL mode for grayscale
    }

    channel_dropdown = mo.ui.dropdown(
        options=_channel_options, value="Grayscale", label="Select Channel"
    )
    enable_autocontrast = mo.ui.checkbox(label="Enable autocontrast", value=True)
    cutoff_slider = mo.ui.slider(
        0, 20, step=1, value=2, label="Autocontrast cutoff (%)", show_value=True
    )
    mo.vstack(
        [
            channel_dropdown,
            enable_autocontrast,
            cutoff_slider,
        ]
    )
    return channel_dropdown, cutoff_slider, enable_autocontrast


@app.cell
def _(channel_dropdown, cutoff_slider, enable_autocontrast, pil_imgs_cropped):
    selected_mode = channel_dropdown.value

    if selected_mode == "L":
        processed_imgs = [img.convert("L") for img in pil_imgs_cropped]
    else:
        processed_imgs = [
            img.getchannel(selected_mode) for img in pil_imgs_cropped
        ]

    if enable_autocontrast.value:
        processed_imgs = [
            ImageOps.autocontrast(img, cutoff=cutoff_slider.value)
            for img in processed_imgs
        ]

    # Show result
    mo.hstack(
        [
            mo.image(src=el, caption=f"[{i}]")
            for (i, el) in enumerate(processed_imgs)
        ]
    )
    return (processed_imgs,)


@app.cell
def _():
    threshold_slider = mo.ui.slider(
        1, 100, step=1, value=15, label="Threshold offset", show_value=True
    )
    mo.vstack([mo.md("## Pupil detection"), threshold_slider])
    return (threshold_slider,)


@app.cell
def _(processed_imgs, threshold_slider):
    def _get_darkest_area(gray):
        ignore, skip, search, inner_skip = 20, 10, 20, 5
        h, w = gray.shape
        min_sum = float("inf")
        best = None
        for y in range(ignore, h - ignore, skip):
            for x in range(ignore, w - ignore, skip):
                s, n = 0, 0
                for dy in range(0, search, inner_skip):
                    if y + dy >= h:
                        break
                    for dx in range(0, search, inner_skip):
                        if x + dx >= w:
                            break
                        s += int(gray[y + dy, x + dx])
                        n += 1
                if s < min_sum and n > 0:
                    min_sum = s
                    best = (x + search // 2, y + search // 2)
        return best


    def _apply_binary_threshold(gray, darkest_val, added):
        thresh = int(darkest_val) + int(added)
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
        return binary


    def _mask_outside_square(image, center, size):
        cx, cy = center
        half = size // 2
        mask = np.zeros_like(image)
        mask[
            max(0, cy - half) : min(image.shape[0], cy + half),
            max(0, cx - half) : min(image.shape[1], cx + half),
        ] = 255
        return cv2.bitwise_and(image, mask)


    def _filter_largest_contour(contours, min_area=500, max_ratio=3.0):
        best, best_area = None, 0
        for c in contours:
            area = cv2.contourArea(c)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(c)
                ratio = max(w / h, h / w) if h > 0 else 999
                if ratio <= max_ratio and area > best_area:
                    best_area = area
                    best = c
        return best


    def _check_ellipse_goodness(binary, contour):
        if len(contour) < 5:
            return 0.0
        ellipse = cv2.fitEllipse(contour)
        mask = np.zeros_like(binary)
        cv2.ellipse(mask, ellipse, 255, -1)
        ellipse_area = int(np.sum(mask == 255))
        if ellipse_area == 0:
            return 0.0
        covered = int(np.sum((binary == 255) & (mask == 255)))
        return covered / ellipse_area


    def _optimize_contours_by_angle(contour):
        pts = contour.reshape(-1, 2)
        if len(pts) < 5:
            return contour
        spacing = max(1, len(pts) // 25)
        centroid = pts.mean(axis=0)
        cos_thresh = np.cos(np.radians(60))
        filtered = []
        for i in range(len(pts)):
            cur = pts[i]
            v1 = pts[i - spacing] - cur
            v2 = pts[(i + spacing) % len(pts)] - cur
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 == 0 or n2 == 0:
                continue
            with np.errstate(invalid="ignore"):
                dot = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            vc = centroid - cur
            mid = (v1 + v2) / 2
            if np.linalg.norm(mid) > 0 and np.dot(vc, mid) >= cos_thresh:
                filtered.append(cur)
        if len(filtered) < 5:
            return contour
        return np.array(filtered, dtype=np.int32).reshape((-1, 1, 2))


    def detect_pupil(pil_img, threshold_offset):
        gray = np.array(pil_img, dtype=np.uint8)
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)

        darkest_pt = _get_darkest_area(gray)
        if darkest_pt is None:
            return None, gray

        darkest_val = int(gray[darkest_pt[1], darkest_pt[0]])
        mask_size = min(gray.shape[0], gray.shape[1]) // 2
        kernel = np.ones((5, 5), np.uint8)

        best_ellipse, best_goodness = None, 0.0
        for offset in [
            threshold_offset - 10,
            threshold_offset,
            threshold_offset + 10,
        ]:
            offset = max(1, offset)
            binary = _apply_binary_threshold(gray, darkest_val, offset)
            binary = _mask_outside_square(binary, darkest_pt, mask_size)
            dilated = cv2.dilate(binary, kernel, iterations=2)
            contours, _ = cv2.findContours(
                dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contour = _filter_largest_contour(
                contours, min_area=200, max_ratio=3.0
            )
            if contour is None or len(contour) < 5:
                continue
            goodness = _check_ellipse_goodness(dilated, contour)
            if goodness > best_goodness:
                best_goodness = goodness
                opt = _optimize_contours_by_angle(contour)
                if len(opt) >= 5:
                    best_ellipse = cv2.fitEllipse(opt)

        return best_ellipse, gray


    pupil_results = []
    result_imgs = []
    for _img in processed_imgs:
        _ellipse, _gray = detect_pupil(_img, threshold_slider.value)
        _display = cv2.cvtColor(_gray, cv2.COLOR_GRAY2RGB)
        if _ellipse is not None:
            _cx, _cy = int(_ellipse[0][0]), int(_ellipse[0][1])
            cv2.ellipse(_display, _ellipse, (0, 255, 0), 2)
            cv2.circle(_display, (_cx, _cy), 5, (255, 50, 50), -1)
        result_imgs.append(Image.fromarray(_display))
        pupil_results.append((_ellipse, _gray))

    mo.hstack(
        [
            mo.image(src=img, caption=f"pupil [{i}]")
            for i, img in enumerate(result_imgs)
        ]
    )
    return (pupil_results,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Iris detection — Hough Circle Transform
    """)
    return


@app.cell
def _():
    hough_median_k = mo.ui.slider(
        1, 15, step=2, value=9, label="Median blur kernel", show_value=True
    )
    hough_dp = mo.ui.slider(
        1.0, 3.0, step=0.1, value=2.5, label="dp (accumulator resolution)", show_value=True
    )
    hough_min_dist = mo.ui.slider(
        5, 500, step=5, value=300, label="minDist (px)", show_value=True
    )
    hough_param1 = mo.ui.slider(
        10, 300, step=5, value=35, label="param1 (Canny high threshold)", show_value=True
    )
    hough_param2 = mo.ui.slider(
        5, 200, step=1, value=100, label="param2 (accumulator threshold)", show_value=True
    )
    hough_min_r = mo.ui.slider(
        0, 200, step=5, value=120, label="minRadius (px)", show_value=True
    )
    hough_max_r = mo.ui.slider(
        0, 400, step=5, value=290, label="maxRadius (px)", show_value=True
    )
    mo.vstack(
        [
            hough_median_k,
            hough_dp,
            hough_min_dist,
            hough_param1,
            hough_param2,
            hough_min_r,
            hough_max_r,
        ]
    )
    return (
        hough_dp,
        hough_max_r,
        hough_median_k,
        hough_min_dist,
        hough_min_r,
        hough_param1,
        hough_param2,
    )


@app.cell
def _(
    hough_dp,
    hough_max_r,
    hough_median_k,
    hough_min_dist,
    hough_min_r,
    hough_param1,
    hough_param2,
    pupil_results,
):
    hough_result_imgs = []
    for _pupil_ellipse, _gray in pupil_results:
        _blurred = cv2.medianBlur(_gray, hough_median_k.value)
        _circles = cv2.HoughCircles(
            _blurred,
            cv2.HOUGH_GRADIENT,
            dp=hough_dp.value,
            minDist=hough_min_dist.value,
            param1=hough_param1.value,
            param2=hough_param2.value,
            minRadius=hough_min_r.value,
            maxRadius=hough_max_r.value,
        )
        _display = cv2.cvtColor(_gray, cv2.COLOR_GRAY2RGB)
        if _pupil_ellipse is not None:
            _pcx, _pcy = int(_pupil_ellipse[0][0]), int(_pupil_ellipse[0][1])
            cv2.ellipse(_display, _pupil_ellipse, (0, 255, 0), 2)
            cv2.circle(_display, (_pcx, _pcy), 4, (255, 50, 50), -1)
        if _circles is not None:
            _circles_int = np.round(_circles[0]).astype(int)
            for _cx, _cy, _r in _circles_int:
                cv2.circle(_display, (_cx, _cy), _r, (255, 140, 0), 2)
                cv2.circle(_display, (_cx, _cy), 3, (255, 140, 0), -1)
        hough_result_imgs.append(Image.fromarray(_display))

    mo.hstack(
        [
            mo.image(src=img, caption=f"hough iris [{i}]")
            for i, img in enumerate(hough_result_imgs)
        ]
    )
    return


if __name__ == "__main__":
    app.run()
