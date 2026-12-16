# Adaptive Illumination Correction and Binarization of Degraded Document Images

**Bahria University, Islamabad (H-11) · CEN 444 · Fall 2026 · BSCS 7A**  
Muhammad Qasim Azhar and Nouman Khan • Instructor Mr. Ihtisham Ullah

This project separates dark writing from unevenly lit paper. Open [the report](CEN444_Report.pdf) or [the executed notebook](Demo.ipynb).

| Input | Final mask |
|---|---|
| ![Shadowed register](samples/shadow.png) | ![Final binary output](samples/shadow_final.png) |

## Setup on macOS or Linux

Open Terminal in the folder containing this README. Use Python 3.11 or 3.12. Installation needs internet once. The demo runs offline after setup.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python live.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two commands.

Open **http://127.0.0.1:8765/** on the same computer. Select a sample or a local PNG/JPEG under 20 MB and click **Run pipeline**. Each panel has a Save PNG link. The server listens on the local computer only. Stop it with Ctrl+C. To run the notebook, install JupyterLab with `python -m pip install jupyterlab` in this environment and run `python -m jupyterlab Demo.ipynb`.

## Terminal demo

```bash
python demo.py
python demo.py samples/scan.png --median 1 --out sharp
python demo.py samples/noise.png --k 0.24 --window 31 --out noise_trial
python demo.py samples/shadow.png --cutoff 0 --clip 0 --out simpler
python demo.py --help
```

Replace the first argument with a new page, for example `python demo.py "/path/to/page.jpg" --out new_page`. Use a new output folder for each run. Default output is demo_output. Look at final.png and features.json, then compare otsu.png, adaptive.png and threshold.png. All mask PNGs have black ink on white paper. For EXIF-oriented photos use an upright version. Convert HEIC files to PNG or JPEG first.

## Change a setting live

| Option | Default | Where to look in pipeline.py |
|---|---|---|
| --median, --sigma | 3, 0 | pipeline applies the median first. Use 1 to skip it. Positive sigma adds Gaussian smoothing. |
| --color, --limit | gray, 1800 | gray_image accepts gray, lab or value. Limit is the maximum long side. |
| --low, --high, --cutoff | 0.65, 1.12, 12 | homomorphic sets low/high gain and radial cutoff. Zero cutoff bypasses FFT. |
| --background | 35 | flatten uses a square closing. A side of 1 bypasses division. |
| --clip, --tile | 1.5, 64 | clahe clips counts and interpolates local mappings. A zero clip bypasses this step. |
| --k, --scale, --window | 0.40, 1.5, 0 | auto_window estimates size. Set an odd side of at least 3 to override it. sauvola compares each value with its threshold. |
| --area, --opening, --closing | 4, 1, 1 | cleanup rejects small components. Binary opening and closing use square odd sides. Side 1 skips the operation. |

## Reproduce the study

```bash
python dataset.py
python evaluate.py
python plots.py
```

The first command optionally exports 24 complete triplets to generated/. Evaluation generates the same inputs in memory, overwrites the study CSVs and samples, and records the selected settings. Run plots.py last to update the charts. The report records one run and does not regenerate automatically. Timings vary across runs. The environment used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, OpenCV headless 5.1.0.95, scikit-image 0.26.0, Pillow 13.0.0, pandas 2.2.3 and Matplotlib 3.10.8. Font rendering and package versions can slightly change scores.

- IDs 00–05 select the Sauvola coefficient and height multiplier. IDs 06–23 are the 18 held-out pages. Each split covers six conditions. Synthetic references come from rendering clean text before damage. Page IDs 06–11 are in samples/ with their matching masks.
- results/tuning.csv contains 90 tuning rows. results/metrics.csv contains each page and method. summary.csv reports means and sample standard deviations. quality.csv compares stages to clean grayscale images. ablation.csv and sensitivity.csv change one setting or remove a stage. features.csv describes components. timing.csv records seven warm runs at 999,600 pixels.
- For an external test, put images in inputs/ and aligned, dark-ink PNG masks with identical stems in masks/. Run `python evaluate_pairs.py inputs masks --out external_results.csv`. This uses native resolution, so use images that fit memory. The included phone-photo and DIBCO evaluation plan requires separately sourced images and labels. No scores are claimed for those collections.
- The additional scan is [scikit-image data.page()](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.page), a 384 × 191 scanned page used for visual comparison. No reference mask is assumed. Synthetic documents use Matplotlib's bundled DejaVu fonts. See [scikit-image licensing](https://github.com/scikit-image/scikit-image/blob/main/LICENSE.txt) for upstream terms.

## Findings

| Method | Mean precision | Mean recall | Mean F1 | Mean IoU |
|---|---:|---:|---:|---:|
| Otsu | 0.265 | 0.987 | 0.375 | 0.262 |
| Adaptive Gaussian | 0.463 | 0.984 | 0.607 | 0.459 |
| Full pipeline | 0.764 | 0.869 | 0.811 | 0.686 |

![Mean F1 by condition](results/conditions.png)

The full pipeline rejects many dark paper pixels. Its median filter also removes thin strokes. Disabling that filter improved overall F1 to 0.836 in an exploratory comparison. The default 3 × 3 filter helped on the impulse-noise subset. Covered text cannot be recovered. These scores describe the generated registers and do not establish OCR accuracy on real photographs.
