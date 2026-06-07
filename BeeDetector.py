"""
BeeDetector.py  —  Honey Bee Detector (v2.0)
Improvements over v1.0:
  • Better detection  : CLAHE + brown mask + solidity filter (from exp19)
  • GUI features      : Save result, detection history log, clear history
  • Analytics panel   : Precision/Recall/F1, confidence bar, session stats
  • Video support     : Load & process video files frame-by-frame
Author : Kampa Aravind (23BQ1A6153)
Dept of AI & ML, VVIT
"""

import cv2
import numpy as np
import csv
import os
import time
import datetime
from tkinter import (Tk, Label, Button, filedialog, StringVar,
                     Frame, LabelFrame, Text, Scrollbar, END,
                     IntVar, Scale, HORIZONTAL, ttk)
from PIL import Image, ImageTk


# ── HSV colour ranges (optimised from exp19) ────────────────────────────────
YELLOW_LOWER = np.array([15,  60,  60])
YELLOW_UPPER = np.array([40, 255, 255])
BLACK_LOWER  = np.array([0,   0,   0])
BLACK_UPPER  = np.array([180, 255, 50])
BROWN_LOWER  = np.array([8,  50,  40])
BROWN_UPPER  = np.array([20, 255, 200])

MIN_CONTOUR_AREA = 400
MAX_CONTOUR_AREA = 20000
MIN_ASPECT       = 0.3
MAX_ASPECT       = 3.5
MIN_SOLIDITY     = 0.4


# ── Core detection (exp19 algorithm) ────────────────────────────────────────

def detect_bees(image: np.ndarray) -> tuple[np.ndarray, int, float]:
    """
    Detect bees using CLAHE + HSV segmentation + contour filtering.

    Returns
    -------
    annotated : np.ndarray  BGR image with bounding boxes
    count     : int         number of bees detected
    elapsed_ms: float       processing time in milliseconds
    """
    t0 = time.perf_counter()

    # CLAHE contrast enhancement (L channel in LAB)
    lab      = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b  = cv2.split(lab)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l        = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    hsv     = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Three colour masks
    yellow_mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    black_mask  = cv2.inRange(hsv, BLACK_LOWER,  BLACK_UPPER)
    brown_mask  = cv2.inRange(hsv, BROWN_LOWER,  BROWN_UPPER)
    combined    = cv2.bitwise_or(cv2.bitwise_or(yellow_mask, black_mask), brown_mask)

    # Morphology
    k9 = np.ones((9, 9), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k9)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k3)
    combined = cv2.dilate(combined, k3, iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated = image.copy()
    count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if MIN_CONTOUR_AREA < area < MAX_CONTOUR_AREA:
            x, y, w, h = cv2.boundingRect(cnt)
            ratio = w / max(h, 1)
            if MIN_ASPECT < ratio < MAX_ASPECT:
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                solidity  = area / hull_area if hull_area > 0 else 0
                if solidity > MIN_SOLIDITY:
                    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 165, 255), 2)
                    cv2.putText(annotated, f"Bee {count + 1}", (x, y - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
                    count += 1

    elapsed = (time.perf_counter() - t0) * 1000
    cv2.putText(annotated, f"Bees: {count}  |  {elapsed:.1f}ms", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    return annotated, count, elapsed


def compute_metrics(detected: int, ground_truth: int) -> dict:
    """Compute precision, recall, F1, accuracy given detection vs ground truth."""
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


# ── GUI ──────────────────────────────────────────────────────────────────────

class BeeDetectorApp:
    def __init__(self, root: Tk):
        self.root = root
        self.root.title("🐝  Honey Bee Detector  v2.0")
        self.root.resizable(True, True)

        self.status_var     = StringVar(value="Ready — upload an image, video, or start live detection.")
        self.gt_var         = IntVar(value=1)     # ground-truth count for metrics
        self.cap            = None
        self.live_running   = False
        self.session_counts = []                  # bee counts per detection
        self.session_times  = []                  # processing times per detection
        self.history_rows   = []                  # for CSV export
        self.last_annotated = None                # last annotated frame/image

        self._build_ui()

    # ── UI construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        # ── header ──
        hdr = Frame(self.root, bg="#E87A00", pady=8)
        hdr.pack(fill="x")
        Label(hdr, text="🐝  Honey Bee Detector  v2.0",
              bg="#E87A00", fg="white",
              font=("Helvetica", 17, "bold")).pack()
        Label(hdr, text="Kampa Aravind (23BQ1A6153) · VVIT · Dept of AI & ML",
              bg="#E87A00", fg="#FFE0A0",
              font=("Helvetica", 9)).pack()

        # ── main area: image panel + right panel ──
        main = Frame(self.root)
        main.pack(fill="both", expand=True, padx=8, pady=6)

        # left: image panel
        left = Frame(main, bg="#1A1A1A")
        left.pack(side="left", fill="both", expand=True)
        self.panel = Label(left, bg="#1A1A1A")
        self.panel.pack(padx=4, pady=4)
        self._set_placeholder()

        # right: analytics + history
        right = Frame(main, width=240)
        right.pack(side="right", fill="y", padx=(8, 0))
        right.pack_propagate(False)
        self._build_right_panel(right)

        # ── controls row ──
        ctrl = Frame(self.root, pady=5)
        ctrl.pack()

        btn_cfg = dict(width=16, font=("Helvetica", 9))
        Button(ctrl, text="📂 Upload Image",  command=self.upload_image,  **btn_cfg).grid(row=0, column=0, padx=4, pady=2)
        Button(ctrl, text="🎬 Upload Video",  command=self.upload_video,  **btn_cfg).grid(row=0, column=1, padx=4, pady=2)
        Button(ctrl, text="📷 Live Webcam",   command=self.start_live,    **btn_cfg).grid(row=0, column=2, padx=4, pady=2)
        Button(ctrl, text="⏹ Stop Live",      command=self.stop_live,     **btn_cfg).grid(row=0, column=3, padx=4, pady=2)
        Button(ctrl, text="💾 Save Result",   command=self.save_result,   **btn_cfg).grid(row=1, column=0, padx=4, pady=2)
        Button(ctrl, text="📊 Export CSV",    command=self.export_csv,    **btn_cfg).grid(row=1, column=1, padx=4, pady=2)
        Button(ctrl, text="🗑 Clear History", command=self.clear_history, **btn_cfg).grid(row=1, column=2, padx=4, pady=2)

        # ground-truth spinbox for metrics
        gt_frame = Frame(ctrl)
        gt_frame.grid(row=1, column=3, padx=4)
        Label(gt_frame, text="Ground truth:", font=("Helvetica", 8)).pack(side="left")
        ttk.Spinbox(gt_frame, from_=0, to=200, textvariable=self.gt_var,
                    width=4).pack(side="left", padx=2)

        # ── status bar ──
        Label(self.root, textvariable=self.status_var,
              fg="#555", font=("Helvetica", 9),
              anchor="w").pack(fill="x", padx=10, pady=(0, 6))

    def _build_right_panel(self, parent):
        # ── Analytics ──
        af = LabelFrame(parent, text="📈  Analytics", font=("Helvetica", 9, "bold"),
                        padx=6, pady=4)
        af.pack(fill="x", pady=(0, 6))

        rows = [
            ("Bees detected",  "lbl_count"),
            ("Precision",      "lbl_prec"),
            ("Recall",         "lbl_rec"),
            ("F1-Score",       "lbl_f1"),
            ("Process time",   "lbl_time"),
            ("Session avg",    "lbl_avg"),
            ("Session total",  "lbl_total"),
        ]
        for i, (text, attr) in enumerate(rows):
            Label(af, text=text + ":", font=("Helvetica", 8),
                  fg="#777", anchor="w").grid(row=i, column=0, sticky="w")
            lbl = Label(af, text="—", font=("Helvetica", 8, "bold"),
                        fg="#222", anchor="e", width=8)
            lbl.grid(row=i, column=1, sticky="e")
            setattr(self, attr, lbl)

        # ── History log ──
        hf = LabelFrame(parent, text="📋  Detection Log", font=("Helvetica", 9, "bold"),
                        padx=4, pady=4)
        hf.pack(fill="both", expand=True)

        sb = Scrollbar(hf)
        sb.pack(side="right", fill="y")
        self.history_box = Text(hf, width=26, font=("Courier", 8),
                                yscrollcommand=sb.set, state="disabled",
                                bg="#F9F6F0", relief="flat")
        self.history_box.pack(fill="both", expand=True)
        sb.config(command=self.history_box.yview)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _set_placeholder(self):
        blank = np.full((360, 560, 3), 26, dtype=np.uint8)
        cv2.putText(blank, "No image loaded", (130, 185),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2)
        self._show_cv(blank)

    def _show_cv(self, img_bgr: np.ndarray):
        h, w     = img_bgr.shape[:2]
        max_w, max_h = 640, 400
        scale    = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
        rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        imgtk  = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.panel.configure(image=imgtk)
        self.panel.image = imgtk

    def _update_analytics(self, count: int, elapsed: float):
        """Update the right-panel analytics labels after each detection."""
        gt      = self.gt_var.get()
        metrics = compute_metrics(count, gt)

        self.session_counts.append(count)
        self.session_times.append(elapsed)

        self.lbl_count.config(text=str(count),
                              fg="#D26000" if count > 0 else "#888")
        self.lbl_prec.config( text=f"{metrics['precision']*100:.1f}%")
        self.lbl_rec.config(  text=f"{metrics['recall']*100:.1f}%")
        self.lbl_f1.config(   text=f"{metrics['f1']*100:.1f}%")
        self.lbl_time.config( text=f"{elapsed:.1f} ms")
        self.lbl_avg.config(  text=f"{sum(self.session_counts)/len(self.session_counts):.1f}")
        self.lbl_total.config(text=str(len(self.session_counts)))

    def _log_entry(self, source: str, count: int, elapsed: float):
        """Append a timestamped row to the history text box and history_rows list."""
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        gt = self.gt_var.get()
        m  = compute_metrics(count, gt)
        line = (f"[{ts}] {source}\n"
                f"  Bees:{count}  GT:{gt}  "
                f"P:{m['precision']*100:.0f}%  "
                f"R:{m['recall']*100:.0f}%\n")
        self.history_box.config(state="normal")
        self.history_box.insert(END, line)
        self.history_box.see(END)
        self.history_box.config(state="disabled")

        self.history_rows.append({
            "timestamp": ts, "source": source,
            "detected": count, "ground_truth": gt,
            "precision": round(m["precision"], 4),
            "recall":    round(m["recall"],    4),
            "f1":        round(m["f1"],        4),
            "time_ms":   round(elapsed, 2),
        })

    # ── Image upload ─────────────────────────────────────────────────────────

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
        annotated, count, elapsed = detect_bees(img)
        self.last_annotated = annotated
        self._show_cv(annotated)
        self._update_analytics(count, elapsed)
        self._log_entry(os.path.basename(path), count, elapsed)
        self.status_var.set(
            f"✅  {count} bee{'s' if count != 1 else ''} detected  |  "
            f"{elapsed:.1f} ms  |  {os.path.basename(path)}")

    # ── Video file support ────────────────────────────────────────────────────

    def upload_video(self):
        self.stop_live()
        path = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.webm")])
        if not path:
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.status_var.set("❌  Could not open video.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 30
        skip         = max(1, int(fps // 5))   # process ~5 frames/sec of video

        frame_idx  = 0
        max_count  = 0
        best_frame = None

        self.status_var.set(f"🎬  Processing video…  ({total_frames} frames)")
        self.root.update_idletasks()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % skip == 0:
                annotated, count, elapsed = detect_bees(frame)
                self._show_cv(annotated)
                self.root.update_idletasks()
                if count > max_count:
                    max_count  = count
                    best_frame = annotated
                self._update_analytics(count, elapsed)
            frame_idx += 1

        cap.release()

        if best_frame is not None:
            self.last_annotated = best_frame
            self._show_cv(best_frame)

        self._log_entry(os.path.basename(path), max_count, 0)
        self.status_var.set(
            f"✅  Video done  |  Peak bees in a frame: {max_count}  |  "
            f"{frame_idx} frames processed")

    # ── Live webcam ───────────────────────────────────────────────────────────

    def start_live(self):
        if self.live_running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_var.set("❌  Cannot open webcam.")
            return
        self.live_running = True
        self.status_var.set("📷  Live detection running — press Stop to end.")
        self._live_loop()

    def _live_loop(self):
        if not self.live_running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if ret:
            annotated, count, elapsed = detect_bees(frame)
            self.last_annotated = annotated
            self._show_cv(annotated)
            self._update_analytics(count, elapsed)
            self.status_var.set(
                f"📷  Live — {count} bee{'s' if count != 1 else ''}  |  "
                f"{elapsed:.1f} ms/frame")
        self.root.after(30, self._live_loop)

    def stop_live(self):
        self.live_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self._set_placeholder()
        self.status_var.set("⏹  Live detection stopped.")

    # ── Save / Export ─────────────────────────────────────────────────────────

    def save_result(self):
        """Save the last annotated frame to a user-chosen file."""
        if self.last_annotated is None:
            self.status_var.set("⚠️  No result to save yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
            initialfile=f"bee_result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        if not path:
            return
        cv2.imwrite(path, self.last_annotated)
        self.status_var.set(f"💾  Saved → {os.path.basename(path)}")

    def export_csv(self):
        """Export full detection history to a CSV file."""
        if not self.history_rows:
            self.status_var.set("⚠️  No history to export yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile=f"bee_history_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        if not path:
            return
        fields = ["timestamp", "source", "detected", "ground_truth",
                  "precision", "recall", "f1", "time_ms"]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.history_rows)
        self.status_var.set(
            f"📊  Exported {len(self.history_rows)} rows → {os.path.basename(path)}")

    def clear_history(self):
        self.session_counts.clear()
        self.session_times.clear()
        self.history_rows.clear()
        self.history_box.config(state="normal")
        self.history_box.delete("1.0", END)
        self.history_box.config(state="disabled")
        for lbl in (self.lbl_count, self.lbl_prec, self.lbl_rec,
                    self.lbl_f1, self.lbl_time, self.lbl_avg, self.lbl_total):
            lbl.config(text="—", fg="#222")
        self.status_var.set("🗑  History cleared.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = Tk()
    app  = BeeDetectorApp(root)
    root.mainloop()
