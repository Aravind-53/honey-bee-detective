"""
exp.py  —  Experiment 1: Basic HSV colour-segmentation bee detector
Author : Kampa Aravind (23BQ1A6153)
"""

import cv2
import numpy as np
import sys

IMAGE_PATH = "xbee2.jpg"      # change to your test image


def run(path: str = IMAGE_PATH):
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Cannot open {path}")
        sys.exit(1)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Yellow component of bee body
    yellow_mask = cv2.inRange(hsv,
                              np.array([20, 100, 100]),
                              np.array([35, 255, 255]))

    # Black stripes
    black_mask = cv2.inRange(hsv,
                             np.array([0,   0,   0]),
                             np.array([180, 255, 60]))

    combined = cv2.bitwise_or(yellow_mask, black_mask)

    # Noise removal
    kernel   = np.ones((5, 5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    # Contour detection
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = img.copy()
    count  = 0
    for cnt in contours:
        if 400 < cv2.contourArea(cnt) < 20000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 165, 255), 2)
            count += 1

    print(f"[Exp-1] Bees detected: {count}")
    cv2.imshow("Exp 1 — Basic HSV Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH
    run(p)
