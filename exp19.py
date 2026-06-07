"""
exp19.py  —  Experiment 19 (v2): Final optimised detector
New in v2:
  • Batch mode: pass a folder path to evaluate all images at once
  • Aggregated precision / recall / F1 across the batch
  • Per-image CSV report written alongside the folder
Author : Kampa Aravind (23BQ1A6153)
"""

import cv2
import numpy as np
import sys
import time
import os
import csv

IMAGE_PATH   = "xbee4.jpg"
GROUND_TRUTH = 1


# ── Detection ────────────────────────────────────────────────────────────────

def detect(img: np.ndarray) -> tuple[np.ndarray, int, float]:
    t0 = time.perf_counter()

    lab     = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l       = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, np.array([15, 60, 60]),  np.array([40, 255, 255]))
    black_mask  = cv2.inRange(hsv, np.array([0,  0,  0]),   np.array([180, 255, 50]))
    brown_mask  = cv2.inRange(hsv, np.array([8, 50, 40]),   np.array([20, 255, 200]))
    combined    = cv2.bitwise_or(cv2.bitwise_or(yellow_mask, black_mask), brown_mask)

    k9 = np.ones((9, 9), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE,  k9)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,   k3)
    combined = cv2.dilate(combined, k3, iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    result = img.copy()
    count  = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 400 < area < 20000:
            x, y, w, h = cv2.boundingRect(cnt)
            ratio = w / max(h, 1)
            if 0.3 < ratio < 3.5:
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                solidity  = area / hull_area if hull_area > 0 else 0
                if solidity > 0.4:
                    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 165, 255), 2)
                    cv2.putText(result, f"Bee {count+1}", (x, y - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
                    count += 1

    elapsed = (time.perf_counter() - t0) * 1000
    cv2.putText(result, f"Bees: {count}  |  {elapsed:.1f}ms", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    return result, count, elapsed


def compute_metrics(detected: int, ground_truth: int) -> dict:
    tp = min(detected, ground_truth)
    fp = max(0, detected - ground_truth)
    fn = max(0, ground_truth - detected)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    accuracy  = tp / ground_truth if ground_truth > 0 else 0.0
    return dict(precision=precision, recall=recall, f1=f1,
                accuracy=accuracy, tp=tp, fp=fp, fn=fn)


# ── Single image mode ─────────────────────────────────────────────────────────

def run_single(path: str, ground_truth: int):
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Cannot open {path}")
        sys.exit(1)

    annotated, count, elapsed = detect(img)
    metrics = compute_metrics(count, ground_truth)

    print(f"\n[Exp-19]  File      : {os.path.basename(path)}")
    print(f"          Detected  : {count}  |  Ground truth : {ground_truth}")
    print(f"          Precision : {metrics['precision']:.4f}")
    print(f"          Recall    : {metrics['recall']:.4f}")
    print(f"          F1-Score  : {metrics['f1']:.4f}")
    print(f"          Accuracy  : {metrics['accuracy']*100:.1f}%")
    print(f"          Time      : {elapsed:.1f} ms")

    cv2.imshow("Exp 19 — Final Optimised Detector", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Batch mode ────────────────────────────────────────────────────────────────

def run_batch(folder: str, ground_truth: int):
    """
    Process every image in `folder`, print per-image results,
    write a CSV report, and print aggregated metrics.
    """
    exts    = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    images  = [f for f in sorted(os.listdir(folder))
               if f.lower().endswith(exts)]

    if not images:
        print(f"[ERROR] No images found in {folder}")
        sys.exit(1)

    print(f"\n[Exp-19 Batch]  Folder : {folder}  ({len(images)} images)\n")
    print(f"{'File':<30} {'Det':>4} {'GT':>4} {'Prec':>6} {'Rec':>6} {'F1':>6} {'ms':>6}")
    print("-" * 65)

    rows = []
    all_prec, all_rec, all_f1 = [], [], []

    for fname in images:
        path = os.path.join(folder, fname)
        img  = cv2.imread(path)
        if img is None:
            print(f"  [SKIP] {fname}")
            continue
        _, count, elapsed = detect(img)
        m = compute_metrics(count, ground_truth)

        all_prec.append(m["precision"])
        all_rec.append(m["recall"])
        all_f1.append(m["f1"])

        print(f"{fname:<30} {count:>4} {ground_truth:>4} "
              f"{m['precision']*100:>5.1f}% {m['recall']*100:>5.1f}% "
              f"{m['f1']*100:>5.1f}% {elapsed:>5.1f}")

        rows.append({
            "file": fname, "detected": count, "ground_truth": ground_truth,
            "precision": round(m["precision"], 4),
            "recall":    round(m["recall"],    4),
            "f1":        round(m["f1"],        4),
            "time_ms":   round(elapsed, 2),
        })

    # Aggregated summary
    n = len(rows)
    if n > 0:
        print("-" * 65)
        print(f"{'AVERAGE':<30} {'':>4} {'':>4} "
              f"{sum(all_prec)/n*100:>5.1f}% "
              f"{sum(all_rec)/n*100:>5.1f}% "
              f"{sum(all_f1)/n*100:>5.1f}%")

    # Write CSV
    csv_path = os.path.join(folder, "batch_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file", "detected", "ground_truth",
                           "precision", "recall", "f1", "time_ms"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  Report written → {csv_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH
    gt   = int(sys.argv[2]) if len(sys.argv) > 2 else GROUND_TRUTH

    if os.path.isdir(path):
        run_batch(path, gt)
    else:
        run_single(path, gt)
