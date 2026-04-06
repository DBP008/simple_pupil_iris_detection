# 👁️ Simple Pupil and Iris Detection

**🌐 Try it live on GitHub Pages: [HERE](https://dbp008.github.io/simple_pupil_iris_detection/)**

A powerful and interactive Marimo notebook designed for pupil and iris detection. This tool provides both an interactive web application for parameter tuning and a batch script mode for processing bulk datasets.

## 📦 Requirements

This project is built with [Marimo](https://marimo.io/) 🌊🍃 and uses inline script dependencies. 

The easiest way to run the project is using [uv](https://github.com/astral-sh/uv), which will automatically resolve and install necessary dependencies like `numpy`, `opencv-python`, and `Pillow`.

## 🖥️ 1. App Mode (Interactive)

App mode enables a web interface where you can upload images, adjust algorithm parameters (like binarization thresholds and Hough Circle transform parameters), and visually inspect the results in real-time.

**🚀 How to run:**
```bash
uv run marimo edit notebook.py
```
**OR, to just run the frontend without the code editor:**
```bash
uv run marimo run notebook.py
```

**🔄 Workflow:**
1. 🌐 Open the provided localhost link in your browser.
2. 📤 Upload one or more eye images using the upload area.
3. 🎛️ Adjust the **Pupil Detection** and **Iris Detection** sliders until the annotations (green and blue overlays) accurately track the features.
4. ⬇️ Scroll to the bottom to download a `measurements.csv` file or a complete `.zip` archive containing annotated JPEGs and the CSV.

## ⚙️ 2. Script Mode (Batch Processing)

Script mode runs the notebook headlessly. It automatically processes all images in a local `data/` directory without requiring any manual uploading or clicking in an interface. 

**🛠️ How to setup and run:**
1. 📁 Create a directory named `data/` in the same folder as the script.
2. 🖼️ Add your source images (`.jpg`, `.png`, etc.) to the `data/` directory.
3. 🚀 Execute the notebook as a standard Python script:

```bash
uv run python notebook.py
```

**🔄 Workflow:**
- 🔍 The script will automatically fetch all images inside the `data/` folder.
- 🧮 It will process the pupil and iris bindings using the default UI parameter values.
- 📁 Once finished, it creates a new timestamped folder inside a `results/` directory (e.g., `results/20260406-153000`).
- 💾 The results folder will contain the `measurements.csv` file and all the annotated JPEGs.