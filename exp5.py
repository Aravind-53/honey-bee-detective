"""
exp5.py  —  Experiment 5: Improved morphology + contour filtering
Author : Kampa Aravind (23BQ1A6153)
"""

import cv2
import numpy as np
import sys

IMAGE_PATH = "xbee3.jpg"


def run(path: str = IMAGE_PATH):
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Cannot open {path}")
        sys.exit(1)

    # Slight Gaussian blur before HSV conversion reduces colour noise
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, np.array([18, 80, 80]),  np.array([38, 255, 255]))
    black_mask  = cv2.inRange(hsv, np.array([0,  0,  0]),   np.array([180, 255, 55]))
    combined    = cv2.bitwise_or(yellow_mask, black_mask)

    # Two-pass morphology: close then open
    k7 = np.ones((7, 7), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k7)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k3)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = img.copy()
    count  = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 500 < area < 15000:
            x, y, w, h = cv2.boundingRect(cnt)
            # Aspect-ratio guard — bees are roughly square-ish
            ratio = w / max(h, 1)
            if 0.4 < ratio < 3.0:
                cv2.rectangle(result, (x, y), (x + w, y + h), (0, 200, 50), 2)
                cv2.putText(result, f"#{count+1}", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 50), 1)
                count += 1

    cv2.putText(result, f"Bees: {count}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 50), 2)

    print(f"[Exp-5] Bees detected: {count}")
    cv2.imshow("Exp 5 — Improved Morphology", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else IMAGE_PATH
    run(p)
