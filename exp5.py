"""
exp5.py  —  Experiment 5 (v2): Improved morphology + contour filtering
Changes from v1: added solidity filter, elapsed time, and on-image stats.
Author : Kampa Aravind (23BQ1A6153)
"""

import cv2
import numpy as np
import sys
import time

IMAGE_PATH = "xbee3.jpg"


def run(path: str = IMAGE_PATH):
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Cannot open {path}")
        sys.exit(1)

    t0      = time.perf_counter()
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, np.array([18, 80, 80]),  np.array([38, 255, 255]))
    black_mask  = cv2.inRange(hsv, np.array([0,  0,  0]),   np.array([180, 255, 55]))
    combined    = cv2.bitwise_or(yellow_mask, black_mask)

    k7 = np.ones((7, 7), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k7)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k3)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    result = img.copy()
    count  = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 500 < area < 15000:
            x, y, w, h = cv2.boundingRect(cnt)
            ratio = w / max(h, 1)
            if 0.4 < ratio < 3.0:
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                solidity  = area / hull_area if hull_area > 0 else 0
                if solidity > 0.35:          # NEW: solidity guard
                    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 200, 50), 2)
                    cv2.putText(result, f"#{count+1}", (x, y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 50), 1)
                    count += 1

    elapsed = (time.perf_counter() - t0) * 1000
    cv2.putText(result, f"Bees: {count}  |  {elapsed:.1f}ms", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 50), 2)

    print(f"[Exp-5]  Bees: {count}  |  Time: {elapsed:.1f} ms")
    cv2.imshow("Exp 5 — Improved Morphology + Solidity", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH
    run(p)
