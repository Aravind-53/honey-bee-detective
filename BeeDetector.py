"""
BeeDetector.py
Bee Detection using OpenCV — color segmentation + contour detection
Author: Kampa Aravind (23BQ1A6153)
Dept of AI & ML, VVIT
"""

import cv2
import numpy as np
from tkinter import Tk, Label, Button, filedialog, StringVar, Frame
from PIL import Image, ImageTk


# ── HSV colour ranges ────────────────────────────────────────────────────────
YELLOW_LOWER = np.array([20, 100, 100])
YELLOW_UPPER = np.array([35, 255, 255])
BLACK_LOWER  = np.array([0,   0,   0])
BLACK_UPPER  = np.array([180, 255, 60])

MIN_CONTOUR_AREA = 500   # px²  — filters noise
MAX_CONTOUR_AREA = 15000 # px²  — filters large non-bee blobs


def detect_bees(image: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Detect bees in a BGR image using HSV colour segmentation + contour detection.

    Returns
    -------
    annotated : np.ndarray   BGR image with bounding boxes drawn
    count     : int          number of bees detected
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    black_mask  = cv2.inRange(hsv, BLACK_LOWER,  BLACK_UPPER)
    combined    = cv2.bitwise_or(yellow_mask, black_mask)

    # Morphological closing — fills gaps inside bee bodies
    kernel   = np.ones((7, 7), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated = image.copy()
    count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 165, 255), 2)
            cv2.putText(annotated, f"Bee {count + 1}", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            count += 1

    cv2.putText(annotated, f"Total bees: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
    return annotated, count


# ── GUI ───────────────────────────────────────────────────────────────────────

class BeeDetectorApp:
    def __init__(self, root: Tk):
        self.root = root
        self.root.title("Honey Bee Detector")
        self.root.resizable(False, False)

        self.status_var = StringVar(value="Upload an image or start live detection.")

        # ── header ──
        header = Frame(root, bg="#FFA500", pady=8)
        header.pack(fill="x")
        Label(header, text="🐝  Honey Bee Detector", bg="#FFA500",
              fg="white", font=("Helvetica", 16, "bold")).pack()

        # ── image panel ──
        self.panel = Label(root, bg="#222")
        self.panel.pack(padx=10, pady=10)
        self._set_placeholder()

        # ── controls ──
        ctrl = Frame(root, pady=6)
        ctrl.pack()
        Button(ctrl, text="📂  Upload image",  width=18, command=self.upload_image).grid(row=0, column=0, padx=6)
        Button(ctrl, text="📷  Live webcam",   width=18, command=self.start_live).grid(row=0, column=1, padx=6)
        Button(ctrl, text="⏹  Stop live",      width=18, command=self.stop_live).grid(row=0, column=2, padx=6)

        # ── status bar ──
        Label(root, textvariable=self.status_var, fg="#555",
              font=("Helvetica", 10)).pack(pady=(0, 8))

        self.cap       = None
        self.live_running = False

    # ── helpers ──────────────────────────────────────────────────────────────

    def _set_placeholder(self):
        blank = np.full((360, 640, 3), 34, dtype=np.uint8)
        cv2.putText(blank, "No image loaded", (180, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (120, 120, 120), 2)
        self._show_cv(blank)

    def _show_cv(self, img_bgr: np.ndarray):
        h, w = img_bgr.shape[:2]
        max_w, max_h = 700, 420
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
        rgb   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.panel.configure(image=imgtk)
        self.panel.image = imgtk

    # ── image upload ──────────────────────────────────────────────────────────

    def upload_image(self):
        self.stop_live()
        path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            self.status_var.set("❌  Could not read image.")
            return
        annotated, count = detect_bees(img)
        self._show_cv(annotated)
        self.status_var.set(f"✅  Detected {count} bee{'s' if count != 1 else ''} in the image.")

    # ── live webcam ───────────────────────────────────────────────────────────

    def start_live(self):
        if self.live_running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_var.set("❌  Cannot open webcam.")
            return
        self.live_running = True
        self.status_var.set("📷  Live detection running… press Stop to end.")
        self._live_loop()

    def _live_loop(self):
        if not self.live_running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if ret:
            annotated, count = detect_bees(frame)
            self._show_cv(annotated)
            self.status_var.set(f"📷  Live — {count} bee{'s' if count != 1 else ''} in frame")
        self.root.after(30, self._live_loop)   # ~33 fps

    def stop_live(self):
        self.live_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self._set_placeholder()
        self.status_var.set("⏹  Live detection stopped.")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = Tk()
    app  = BeeDetectorApp(root)
    root.mainloop()
