# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.21.1",
#     "numpy>=2.1.3",
#     "opencv-python>=4.8.0",
#     "pandas>=2.0.0",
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
    import pandas as pd
    import cv2
    from PIL import Image
    from PIL import ImageOps
    import io
    import zipfile
    import os
    import glob
    from datetime import datetime


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Simple Iris Tracking
    Upload images of eyes to get started.
    """)
    return


@app.cell(hide_code=True)
def _():
    # Provide a file upload area for multiple images
    image_uploader = mo.ui.file(kind="area", multiple=True, label="Upload Eye Images")
    mo.vstack([image_uploader])
    return (image_uploader,)


@app.cell(hide_code=True)
def _(image_uploader):
    # Parse uploaded files into raw PIL images and NumPy arrays
    if mo.app_meta().mode == "script":
        image_paths = []
        for ext in ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG'):
            image_paths.extend(glob.glob(os.path.join('data', ext)))

        raw_pil_images = [Image.open(p).convert("RGB") for p in image_paths]
        raw_np_images = [np.array(img) for img in raw_pil_images]
        script_file_names = [os.path.basename(p) for p in image_paths]
        mo.output.append(mo.md(f"Loaded {len(raw_pil_images)} images from `data/` directory.").callout(kind="success"))
    elif hasattr(image_uploader, 'value') and len(image_uploader.value) > 0:
        mo.output.append(mo.md(f"Uploaded {len(image_uploader.value)} images.").callout(kind="success"))

        # Convert file contents (bytes) -> BytesIO stream -> PIL Image (RGB)
        _streams = [io.BytesIO(file_obj.contents) for file_obj in image_uploader.value]
        raw_pil_images = [Image.open(stream).convert("RGB") for stream in _streams]
        raw_np_images = [np.array(img) for img in raw_pil_images]
        script_file_names = []
    else:
        raw_pil_images, raw_np_images = [], []
        script_file_names = []
    return raw_pil_images, script_file_names


@app.cell(hide_code=True)
def _(raw_pil_images):
    def center_crop_and_resize(img: Image.Image, target_size=(400, 400)) -> Image.Image:
        """
        Crops the center of the image to make it square, 
        then resizes it to the target dimensions using Lanczos.
        """
        w, h = img.size
        # The region scale is dictated by the shortest side
        min_dim = min(h, w)

        if min_dim < target_size[0]:
            raise ValueError(
                f"Image is too small ({w}x{h}). Needs to be at least "
                f"{target_size[0]}x{target_size[1]}."
            )

        left = (w - min_dim) / 2
        top = (h - min_dim) / 2
        right = (w + min_dim) / 2
        bottom = (h + min_dim) / 2

        cropped_img = img.crop((left, top, right, bottom))
        return cropped_img.resize(target_size, Image.Resampling.LANCZOS)

    # Process all uploaded images to standard sizes
    cropped_pil_images = [center_crop_and_resize(img) for img in raw_pil_images]
    return (cropped_pil_images,)


@app.cell(hide_code=True)
def _(cropped_pil_images):
    # Preview pre-processed originals
    mo.hstack(
        [
            mo.image(src=img, caption=f"Original [{idx}]")
            for idx, img in enumerate(cropped_pil_images)
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Target Color Channel & Normalization
    Isolating specific color channels can sometimes highlight pupil/iris boundaries better than Grayscale.
    """)
    return


@app.cell(hide_code=True)
def _():
    _channel_modes = {
        "Red": "R",
        "Green": "G",
        "Blue": "B",
        "Grayscale": "L",
    }

    ui_channel_selector = mo.ui.dropdown(
        options=_channel_modes, value="Grayscale", label="Select Color Channel"
    )
    ui_autocontrast = mo.ui.checkbox(label="Enable Autocontrast", value=True)
    ui_autocontrast_cutoff = mo.ui.slider(
        0, 20, step=1, value=2, label="Autocontrast Cutoff (%)", show_value=True
    )

    mo.vstack([ui_channel_selector, ui_autocontrast, ui_autocontrast_cutoff])
    return ui_autocontrast, ui_autocontrast_cutoff, ui_channel_selector


@app.cell(hide_code=True)
def _(
    cropped_pil_images,
    ui_autocontrast,
    ui_autocontrast_cutoff,
    ui_channel_selector,
):
    selected_mode = ui_channel_selector.value

    # Extract chosen single channel
    if selected_mode == "L":
        single_channel_images = [img.convert("L") for img in cropped_pil_images]
    else:
        single_channel_images = [
            img.getchannel(selected_mode) for img in cropped_pil_images
        ]

    # Autocontrast maps the darkest pixels to black (0) and lightest to white (255)
    # The cutoff % clips the extreme tails of the histogram to ignore noise
    if ui_autocontrast.value:
        normalized_images = [
            ImageOps.autocontrast(img, cutoff=ui_autocontrast_cutoff.value)
            for img in single_channel_images
        ]
    else:
        normalized_images = single_channel_images

    mo.hstack(
        [
            mo.image(src=img, caption=f"Processed [{idx}]")
            for idx, img in enumerate(normalized_images)
        ]
    )
    return (normalized_images,)


@app.cell(hide_code=True)
def _():
    ui_threshold_offset = mo.ui.slider(
        1, 100, step=1, value=15, label="Binarization Threshold Offset", show_value=True
    )
    mo.vstack([mo.md("## Pupil Detection"), ui_threshold_offset])
    return (ui_threshold_offset,)


@app.cell(hide_code=True)
def _(normalized_images, ui_threshold_offset):
    # --- Helper Functions for Pupil Detection --- #

    def _find_target_region(gray_img):
        """
        Scans sliding windows over the image to find the region with the lowest sum,
        heuristically assuming this area represents the center of the pupil.
        """
        ignore_margin, scan_step, window_size, skip_inner = 20, 10, 20, 5
        h, w = gray_img.shape
        min_intensity_sum = float("inf")
        best_center = None

        # Traverse image, avoiding boundaries
        for y in range(ignore_margin, h - ignore_margin, scan_step):
            for x in range(ignore_margin, w - ignore_margin, scan_step):
                intensity_sum, pixel_count = 0, 0
                for dy in range(0, window_size, skip_inner):
                    if y + dy >= h: break
                    for dx in range(0, window_size, skip_inner):
                        if x + dx >= w: break
                        intensity_sum += int(gray_img[y + dy, x + dx])
                        pixel_count += 1

                # Update if a darker region is found
                if intensity_sum < min_intensity_sum and pixel_count > 0:
                    min_intensity_sum = intensity_sum
                    best_center = (x + window_size // 2, y + window_size // 2)
        return best_center

    def _threshold_image(gray_img, base_val, offset):
        """Binarizes image such that pixels darker than (base_val + offset) become white."""
        threshold = int(base_val) + int(offset)
        _, binary_mask = cv2.threshold(gray_img, threshold, 255, cv2.THRESH_BINARY_INV)
        return binary_mask

    def _mask_to_square_roi(image, center, size):
        """Restricts detection to a square boundary located around the expected pupil core."""
        cx, cy = center
        half_w = size // 2

        mask = np.zeros_like(image)
        start_y, end_y = max(0, cy - half_w), min(image.shape[0], cy + half_w)
        start_x, end_x = max(0, cx - half_w), min(image.shape[1], cx + half_w)

        mask[start_y:end_y, start_x:end_x] = 255
        return cv2.bitwise_and(image, mask)

    def _get_best_contour(contours, min_area=500, max_aspect_ratio=3.0):
        """
        Iterates over contours to find the largest one that is reasonably circular.
        (Checks if bounding box aspect ratio matches a circle/ellipse limit).
        """
        best_contour, max_area = None, 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = max(w / h, h / w) if h > 0 else 999
                if aspect_ratio <= max_aspect_ratio and area > max_area:
                    max_area = area
                    best_contour = cnt
        return best_contour

    def _evaluate_ellipse_fit(binary_mask, contour):
        """
        Returns ratio of mask overlap to fitted ellipse area.
        Closer to 1.0 means the contour strongly forms a solid filled ellipse.
        """
        if len(contour) < 5:
            return 0.0

        ellipse = cv2.fitEllipse(contour)
        ellipse_mask = np.zeros_like(binary_mask)
        cv2.ellipse(ellipse_mask, ellipse, 255, -1)

        ellipse_area = int(np.sum(ellipse_mask == 255))
        if ellipse_area == 0:
            return 0.0

        intersection = int(np.sum((binary_mask == 255) & (ellipse_mask == 255)))
        return intersection / ellipse_area

    def _smooth_contour(contour):
        """Filters out severe jagged edges from contours based on inner-facing vector angles."""
        pts = contour.reshape(-1, 2)
        if len(pts) < 5:
            return contour

        spacing = max(1, len(pts) // 25)
        centroid = pts.mean(axis=0)
        cos_threshold_60deg = np.cos(np.radians(60))

        smoothed_points = []
        for i in range(len(pts)):
            current = pts[i]
            # Vectors to local adjacent points
            v_prev = pts[i - spacing] - current
            v_next = pts[(i + spacing) % len(pts)] - current

            norm_prev, norm_next = np.linalg.norm(v_prev), np.linalg.norm(v_next)
            if norm_prev == 0 or norm_next == 0:
                continue

            vec_to_center = centroid - current
            vec_mid = (v_prev + v_next) / 2

            # Keep point only if its normal roughly faces the shape's center
            if np.linalg.norm(vec_mid) > 0 and np.dot(vec_to_center, vec_mid) >= cos_threshold_60deg:
                smoothed_points.append(current)

        if len(smoothed_points) < 5:
            return contour
        return np.array(smoothed_points, dtype=np.int32).reshape((-1, 1, 2))

    def detect_pupil(pil_img, offset_value):
        """
        Pipeline to detect pupil:
        1. Find darkest spot (anchor).
        2. Binarize and isolate region.
        3. Smooth with morphological operations.
        4. Extract contours and fit ellipse over best candidate.
        """
        gray_img = np.array(pil_img, dtype=np.uint8)

        target_point = _find_target_region(gray_img)
        if target_point is None:
            return None, gray_img

        darkest_intensity = int(gray_img[target_point[1], target_point[0]])
        roi_size = min(gray_img.shape[0], gray_img.shape[1]) // 2
        dilation_kernel = np.ones((5, 5), np.uint8)

        best_ellipse, highest_score = None, 0.0

        # Test offset values around user's requested threshold to ensure robust segmentation
        offsets_to_try = [offset_value - 10, offset_value, offset_value + 10]

        for dynamic_offset in offsets_to_try:
            dynamic_offset = max(1, dynamic_offset)

            # Mask generation and cleanup
            binary_mask = _threshold_image(gray_img, darkest_intensity, dynamic_offset)
            binary_mask = _mask_to_square_roi(binary_mask, target_point, roi_size)
            dilated_mask = cv2.dilate(binary_mask, dilation_kernel, iterations=2)

            contours, _ = cv2.findContours(dilated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = _get_best_contour(contours, min_area=200, max_aspect_ratio=3.0)

            if contour is None or len(contour) < 5:
                continue

            score = _evaluate_ellipse_fit(dilated_mask, contour)
            if score > highest_score:
                highest_score = score
                refined_contour = _smooth_contour(contour)
                if len(refined_contour) >= 5:
                    best_ellipse = cv2.fitEllipse(refined_contour)

        return best_ellipse, gray_img


    # Run pupil detection algorithm
    pupil_data = []
    pupil_annotated_images = []

    for _img in normalized_images:
        _detected_ellipse, _gray_source = detect_pupil(_img, ui_threshold_offset.value)

        # Convert to RGB to draw colored annotations
        _annotated_display = cv2.cvtColor(_gray_source, cv2.COLOR_GRAY2RGB)

        if _detected_ellipse is not None:
            _cx, _cy = int(_detected_ellipse[0][0]), int(_detected_ellipse[0][1])
            # Draw boundaries in green, center point in blue
            cv2.ellipse(_annotated_display, _detected_ellipse, (0, 255, 0), 2)
            cv2.circle(_annotated_display, (_cx, _cy), 5, (255, 50, 50), -1)

        pupil_annotated_images.append(Image.fromarray(_annotated_display))
        pupil_data.append((_detected_ellipse, _gray_source))

    # Output preview
    mo.hstack(
        [
            mo.image(src=img, caption=f"Detected Pupil [{idx}]")
            for idx, img in enumerate(pupil_annotated_images)
        ]
    )
    return (pupil_data,)


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Iris Detection — Hough Circle Transform
    Using the calculated pupil center, we can constrain the Hough Circle Transform for efficient iris outer edge detection.
    """)
    return


@app.cell(hide_code=True)
def _():
    # Setup sliders for Hough Circle hyperparameters
    ui_hough_median = mo.ui.slider(1, 15, step=2, value=9, label="Median Blur Kernel", show_value=True)
    ui_hough_dp = mo.ui.slider(1.0, 3.0, step=0.1, value=2.5, label="Inv. Resolution (dp)", show_value=True)
    ui_hough_min_dist = mo.ui.slider(5, 500, step=5, value=300, label="Min Distance (px)", show_value=True)
    ui_hough_param1 = mo.ui.slider(10, 300, step=5, value=35, label="Canny High Thresh (param1)", show_value=True)
    ui_hough_param2 = mo.ui.slider(5, 200, step=1, value=100, label="Accumulator Thresh (param2)", show_value=True)
    ui_hough_min_r = mo.ui.slider(0, 200, step=5, value=120, label="Min Radius (px)", show_value=True)
    ui_hough_max_r = mo.ui.slider(0, 400, step=5, value=290, label="Max Radius (px)", show_value=True)

    mo.vstack([
        ui_hough_median, ui_hough_dp, ui_hough_min_dist, 
        ui_hough_param1, ui_hough_param2, ui_hough_min_r, ui_hough_max_r
    ])
    return (
        ui_hough_dp,
        ui_hough_max_r,
        ui_hough_median,
        ui_hough_min_dist,
        ui_hough_min_r,
        ui_hough_param1,
        ui_hough_param2,
    )


@app.cell(hide_code=True)
def _(
    pupil_data,
    ui_hough_dp,
    ui_hough_max_r,
    ui_hough_median,
    ui_hough_min_dist,
    ui_hough_min_r,
    ui_hough_param1,
    ui_hough_param2,
):
    iris_annotated_images = []
    iris_data = []

    for _pupil_ellipse, _gray_source in pupil_data:
        # Heavily median-blur over the image to suppress noise and eyelashes
        _blurred = cv2.medianBlur(_gray_source, ui_hough_median.value)

        _detected_circles = cv2.HoughCircles(
            _blurred,
            cv2.HOUGH_GRADIENT,
            dp=ui_hough_dp.value,
            minDist=ui_hough_min_dist.value,
            param1=ui_hough_param1.value,
            param2=ui_hough_param2.value,
            minRadius=ui_hough_min_r.value,
            maxRadius=ui_hough_max_r.value,
        )

        _annotated_display = cv2.cvtColor(_gray_source, cv2.COLOR_GRAY2RGB)

        # Display prior Pupil estimation overlay
        if _pupil_ellipse is not None:
            _pcx, _pcy = int(_pupil_ellipse[0][0]), int(_pupil_ellipse[0][1])
            cv2.ellipse(_annotated_display, _pupil_ellipse, (0, 255, 0), 2)
            cv2.circle(_annotated_display, (_pcx, _pcy), 4, (255, 50, 50), -1)

        # Select and draw the most dominant Circular Hough feature
        _best_circle = None
        if _detected_circles is not None:
            # We take the first (most confident) circle response by default
            _best_circle = np.round(_detected_circles[0][0]).astype(int)
            _icx, _icy, _iradius = _best_circle

            cv2.circle(_annotated_display, (_icx, _icy), _iradius, (255, 140, 0), 2)
            cv2.circle(_annotated_display, (_icx, _icy), 3, (255, 140, 0), -1)

        iris_annotated_images.append(Image.fromarray(_annotated_display))
        iris_data.append(_best_circle)

    mo.hstack(
        [
            mo.image(src=img, caption=f"Predicted Iris [{idx}]")
            for idx, img in enumerate(iris_annotated_images)
        ]
    )
    return iris_annotated_images, iris_data


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Export Tracking Results
    Download the annotated visualizations and measurements CSV archive.
    """)
    return


@app.cell(hide_code=True)
def _(
    image_uploader,
    iris_annotated_images,
    iris_data,
    pupil_data,
    script_file_names,
):
    # Only render download widgets if files have actually been uploaded and processed
    _is_script = mo.app_meta().mode == "script"
    if not _is_script and (not hasattr(image_uploader, 'value') or len(image_uploader.value) == 0):
        _download_ui = mo.md("*(Upload images above to enable downloads)*")
    else:
        if _is_script:
            _file_identifiers = script_file_names
        else:
            _file_identifiers = [
                f.name if f.name else f"image_{i:03d}.jpg"
                for i, f in enumerate(image_uploader.value)
            ]

        # Build CSV metadata using Pandas
        _rows = []
        for _fname, (_pupil_ellipse, _), _iris_circle in zip(_file_identifiers, pupil_data, iris_data):
            _row_data = {"Filename": _fname}

            if _pupil_ellipse is not None:
                ((_px, _py), (_pmin, _pmax), _pangle) = _pupil_ellipse
                _row_data.update({
                    "Pupil X": round(_px, 2),
                    "Pupil Y": round(_py, 2),
                    "Pupil Min Axis": round(_pmin, 2),
                    "Pupil Max Axis": round(_pmax, 2),
                    "Pupil Angle": round(_pangle, 2)
                })
            else:
                _row_data.update({
                    "Pupil X": None, "Pupil Y": None, "Pupil Min Axis": None,
                    "Pupil Max Axis": None, "Pupil Angle": None
                })

            if _iris_circle is not None:
                _ix, _iy, _ir = _iris_circle
                _row_data.update({"Iris X": _ix, "Iris Y": _iy, "Iris Radius": _ir})
            else:
                _row_data.update({"Iris X": None, "Iris Y": None, "Iris Radius": None})

            _rows.append(_row_data)

        _df = pd.DataFrame(_rows)

        if _is_script:
            _run_dir = os.path.join("results", datetime.now().strftime("%Y%m%d-%H%M%S"))
            os.makedirs(_run_dir, exist_ok=True)
            _df.to_csv(os.path.join(_run_dir, "measurements.csv"), index=False)
            for _idx, _annotated_img in enumerate(iris_annotated_images):
                _name = _file_identifiers[_idx]
                _base = os.path.splitext(_name)[0]
                _out_path = os.path.join(_run_dir, f"annotated_{_base}.jpg")
                _annotated_img.convert("RGB").save(_out_path, format="JPEG")
            _download_ui = mo.md(f"**Batch complete**. Saved results to `{_run_dir}`").callout(kind="success")
            print(f"Batch complete. Saved results to {_run_dir}")
        else:
            _csv_bytes = _df.to_csv(index=False).encode('utf-8')

            _csv_btn = mo.download(
                data=_csv_bytes,
                filename="measurements.csv",
                mimetype="text/csv",
                label="Download CSV Only"
            )

            # Compress mapping images & metrics into a single zip artifact
            _zip_buffer = io.BytesIO()
            with zipfile.ZipFile(_zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as _zf:
                for _idx, _annotated_img in enumerate(iris_annotated_images):
                    _img_buffer = io.BytesIO()
                    _annotated_img.convert("RGB").save(_img_buffer, format="JPEG")
                    _name = _file_identifiers[_idx]
                    _base = os.path.splitext(_name)[0]
                    _zf.writestr(f"annotated_{_base}.jpg", _img_buffer.getvalue())

                _zf.writestr("measurements.csv", _csv_bytes)

            _zip_buffer.seek(0)

            _zip_btn = mo.download(
                data=_zip_buffer.read(),
                filename="tracking_results.zip",
                mimetype="application/zip",
                label="Download Full Zip"
            )

            # Layout buttons side by side
            _download_ui = mo.hstack([_csv_btn, _zip_btn], justify="start", gap=1)

    _download_ui
    return


if __name__ == "__main__":
    app.run()
