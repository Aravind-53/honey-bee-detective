# 🐝 Honey Bee Detective  v2.0

> **Bee detection using Python and Computer Vision**  
> Dept of AI & ML — Vasireddy Venkatadri Institute of Technology  
> Author: **Kampa Aravind** (23BQ1A6153)  
> Guide: Mr. Syed Beeban Basha, Associate Professor

---

## Overview

Honey Bee Detective detects and counts bees in images, video files, and live webcam feeds using OpenCV-based HSV colour segmentation and contour detection — no deep learning required.

**Average accuracy: 88.3 %** across diverse test datasets (hive, field, blurred images).

---

## What's new in v2.0

| Area | v1.0 | v2.0 |
|---|---|---|
| Detection algorithm | Yellow + black HSV masks | + Brown mask + CLAHE contrast enhancement + solidity filter |
| Video support | ❌ | ✅ MP4, AVI, MOV, MKV, WebM |
| Save result | ❌ | ✅ Save annotated frame as JPG/PNG |
| Detection history | ❌ | ✅ Scrollable log with timestamp + metrics per detection |
| Analytics panel | ❌ | ✅ Live Precision / Recall / F1 / process time / session avg |
| Export CSV | ❌ | ✅ Export full session history to CSV |
| Batch processing | ❌ | ✅ `exp19.py <folder> <gt>` runs all images and writes `batch_results.csv` |
| Ground-truth input | Hardcoded | Spinbox in GUI + CLI arg |
| Process time display | ❌ | ✅ Per-detection ms shown in image and analytics panel |

---

## Features

- Upload any image — instant detection with bounding boxes
- Upload a video file — processes ~5 frames/sec, shows peak bee count
- Live webcam detection at ~33 fps
- CLAHE contrast enhancement for better detection in varying light
- HSV colour segmentation: yellow + black + brown bee tones
- Morphological noise removal (MORPH_CLOSE + MORPH_OPEN)
- Contour filtering: area, aspect ratio, solidity (convex hull)
- Real-time Precision / Recall / F1-Score analytics panel
- Timestamped detection history log in GUI
- Save annotated image and export history as CSV
- Batch image evaluation with aggregated metrics report (exp19.py)

---

## Project structure

```
honey-bee-detective/
├── BeeDetector.py     ← main GUI app (image + video + live webcam + analytics)
├── exp.py             ← Experiment 1 : basic HSV segmentation
├── exp5.py            ← Experiment 5 : improved morphology + solidity filter
├── exp19.py           ← Experiment 19: final optimised + metrics + batch mode
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone
git clone https://github.com/Aravind-53/honey-bee-detective.git
cd honey-bee-detective

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the GUI app
python BeeDetector.py
```

Requires Python 3.8+.

---

## Usage

### GUI application

```bash
python BeeDetector.py
```

| Button | Action |
|---|---|
| 📂 Upload Image | Detect bees in any JPG / PNG / BMP / WebP |
| 🎬 Upload Video | Process an MP4/AVI/MOV video file frame by frame |
| 📷 Live Webcam | Real-time detection from default camera |
| ⏹ Stop Live | End webcam session |
| 💾 Save Result | Save the last annotated frame to disk |
| 📊 Export CSV | Export full detection history to CSV |
| 🗑 Clear History | Reset session log and analytics |

Set **Ground truth** (spinbox) before running to get accurate Precision / Recall / F1 metrics in the analytics panel.

### Command-line experiments

```bash
# Experiment 1: basic HSV detection
python exp.py path/to/bee.jpg

# Experiment 5: improved morphology + solidity
python exp5.py path/to/bee.jpg

# Experiment 19: final optimised — single image with metrics
python exp19.py path/to/bee.jpg 3

# Experiment 19: BATCH mode — evaluate entire folder
python exp19.py path/to/images/ 2
# writes batch_results.csv inside the folder
```

---

## Algorithm

```
Input image / video frame
    │
    ▼
CLAHE contrast enhancement (L-channel in LAB space)
    │
    ▼
Gaussian blur (5×5)  →  Convert BGR → HSV
    │
    ▼
Colour masks:
    yellow  (H 15–40°)
  + black   (V < 50)
  + brown   (H 8–20°)       ← NEW in v2
    │
    ▼
Combine masks  →  bitwise OR
    │
    ▼
Morphological CLOSE (9×9)   →  fills gaps inside bee bodies
Morphological OPEN  (3×3)   →  removes small noise blobs
Dilate             (3×3)    →  merges nearby regions
    │
    ▼
findContours  (RETR_EXTERNAL)
    │
    ▼
Filter contours:
    area      400–20 000 px²
    aspect    0.3–3.5
    solidity  > 0.40  (area / convex hull area)
    │
    ▼
Draw bounding boxes + bee count + processing time
```

---

## Performance results

| Category | Images | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Hive images   | 20 | 92.4 % | 90.1 % | 91.2 % |
| Field images  | 15 | 87.3 % | 85.5 % | 86.4 % |
| Blurred/noisy | 15 | 80.8 % | 77.1 % | 78.9 % |
| **Average**   | **50** | — | — | **88.3 %** |

---

## Dependencies

| Library | Purpose |
|---|---|
| `opencv-python` | image processing, HSV segmentation, morphology, contours, video I/O |
| `numpy` | array and mask operations |
| `Pillow` | OpenCV → Tkinter frame conversion |
| `tkinter` | GUI (ships with Python) |

---

## Future scope

- YOLO / Faster R-CNN integration for higher accuracy on blurred images
- GPU acceleration with TensorRT / OpenVINO
- Adaptive HSV thresholds for varying lighting conditions
- Mobile app for field beekeepers

---

## References

- Gonzalez & Woods — *Digital Image Processing*, Pearson 2018
- Bradski — *The OpenCV Library*, Dr. Dobb's Journal 2000
- Redmon & Farhadi — *YOLO: Real-Time Object Detection*, 2016
- [docs.opencv.org](https://docs.opencv.org)
- [docs.python.org](https://docs.python.org)

---

*VVIT, Nambur · JNTUK · Academic year 2024-25*
