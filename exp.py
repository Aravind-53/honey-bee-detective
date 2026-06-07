"""
exp.py  —  Experiment 1 (v2): Basic HSV colour-segmentation bee detector
Changes from v1: added elapsed time print, improved output formatting.
Author : Kampa Aravind (23BQ1A6153)
"""

import cv2
import numpy as np
import sys
import time

IMAGE_PATH = "xbee2.jpg"


def run(path: str = IMAGE_PATH):
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Cannot open {path}")
        sys.exit(1)

    t0  = time.perf_counter()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv,
                              np.array([20, 100, 100]),
                              np.array([35, 255, 255]))
    black_mask  = cv2.inRange(hsv,
                              np.array([0,   0,   0]),
                              np.array([180, 255, 60]))
    combined    = cv2.bitwise_or(yellow_mask, black_mask)

    kernel   = np.ones((5, 5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    result = img.copy()
    count  = 0
    for cnt in contours:
        if 400 < cv2.contourArea(cnt) < 20000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 165, 255), 2)
            cv2.putText(result, f"#{count+1}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            count += 1

    elapsed = (time.perf_counter() - t0) * 1000
    cv2.putText(result, f"Bees: {count}  |  {elapsed:.1f}ms", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)

    print(f"[Exp-1]  Bees: {count}  |  Time: {elapsed:.1f} ms")
    cv2.imshow("Exp 1 — Basic HSV Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH
    run(p)
