# 🐝 Honey Bee Detective

> **Bee detection using Python and Computer Vision**  
> Dept of AI & ML — Vasireddy Venkatadri Institute of Technology  
> Author: **Kampa Aravind** (23BQ1A6153)  
> Guide: Mr. Syed Beeban Basha, Associate Professor

---

## Overview

Honey Bee Detective detects and counts bees in images and live webcam feeds using
OpenCV-based HSV colour segmentation and contour detection — no deep learning required.

**Average accuracy: 88.3 %** across diverse test datasets (hive, field, blurred images).

---

## Features

- Upload any image and instantly detect + count bees with bounding boxes
- Live webcam detection at ~33 fps
- HSV colour segmentation (yellow + black + brown bee tones)
- Morphological noise removal (MORPH_CLOSE + MORPH_OPEN)
- Contour filtering by area, aspect ratio, and solidity
- Tkinter GUI — no browser needed
- Precision / Recall / F1 metrics (exp19.py)

---

## Project structure

```
honey-bee-detective/
├── BeeDetector.py     ← main application (GUI + image + live webcam)
├── exp.py             ← Experiment 1 : basic HSV segmentation
├── exp5.py            ← Experiment 5 : improved morphology
├── exp19.py           ← Experiment 19: final optimised detector + metrics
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

Requires Python 3.8 +.

---

## Usage

### GUI application

```bash
python BeeDetector.py
```

- Click **Upload image** → select a JPG / PNG → bounding boxes appear instantly.
- Click **Live webcam** → your default camera opens with real-time detection.
- Click **Stop live** to end the webcam session.

### Command-line experiments

```bash
# Basic detection on a single image
python exp.py path/to/bee.jpg

# Improved morphology
python exp5.py path/to/bee.jpg

# Final optimised with metrics (provide ground-truth count as 2nd arg)
python exp19.py path/to/bee.jpg 3
```

---

## Algorithm

```
Input image
    │
    ▼
Convert BGR → HSV
    │
    ▼
Apply colour masks  ─── yellow (20–35 °)  +  black (V < 60)  +  brown (8–20 °)
    │
    ▼
Combine masks  →  bitwise OR
    │
    ▼
Morphological CLOSE (9×9)  →  fills gaps inside bee bodies
Morphological OPEN  (3×3)  →  removes small noise blobs
    │
    ▼
findContours  (RETR_EXTERNAL)
    │
    ▼
Filter by area (400–20 000 px²)
         aspect ratio (0.3–3.5)
         solidity     (> 0.4)
    │
    ▼
Draw bounding boxes  +  bee count
```

---

## Performance results

| Category | Images | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Hive images | 20 | 92.4 % | 90.1 % | 91.2 % |
| Field images | 15 | 87.3 % | 85.5 % | 86.4 % |
| Blurred/noisy | 15 | 80.8 % | 77.1 % | 78.9 % |

---

## Dependencies

| Library | Purpose |
|---|---|
| `opencv-python` | image processing, HSV segmentation, contours |
| `numpy` | array/mask operations |
| `Pillow` | converting OpenCV frames for Tkinter display |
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
