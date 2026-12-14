"""Collect labelled hand-landmark samples from your webcam for training.

Usage (from /backend, with the venv active and training extras installed):

    pip install -r requirements-train.txt
    python collect_data.py --labels A B C 1 2 3 HELLO --samples 150

Controls in the preview window:
    SPACE  start/pause capturing samples for the current label
    N      next label           P  previous label
    Q/ESC  quit (data is saved continuously)

Samples are appended to data/samples.csv as: label, 126 raw landmark floats
(2 hands x 21 landmarks x xyz, zero-padded). Landmarks are computed on the
un-mirrored frame, exactly like the browser app, so training matches inference.
"""
from __future__ import annotations

import argparse
import csv
import os
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_FILE = Path("models/hand_landmarker.task")


def ensure_hand_model() -> str:
    if not MODEL_FILE.exists():
        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmark model to {MODEL_FILE} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    return str(MODEL_FILE)


def result_to_vector(result) -> np.ndarray:
    """MediaPipe result -> 126 floats, zero padded (matches the browser)."""
    out = np.zeros((2, 21, 3), dtype=np.float32)
    for i, lms in enumerate(result.hand_landmarks[:2]):
        out[i] = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
    return out.reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", required=True, help="signs to record, e.g. A B C 1 2 HELLO")
    ap.add_argument("--samples", type=int, default=150, help="samples per label per session")
    ap.add_argument("--camera", type=int, default=0, help="camera index")
    ap.add_argument("--out", default="data/samples.csv")
    args = ap.parse_args()

    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise SystemExit(f"Missing dependency ({exc}). Run: pip install -r requirements-train.txt")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_hand_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists()
    f = open(out_path, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["label"] + [f"f{i}" for i in range(126)])

    idx, captured, capturing, ts = 0, 0, False, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts += 33
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            hands = len(result.hand_landmarks)

            label = args.labels[idx]
            if capturing and hands > 0:
                writer.writerow([label] + [f"{v:.6f}" for v in result_to_vector(result)])
                captured += 1
                if captured >= args.samples:
                    capturing = False
                    f.flush()
                    print(f"Captured {captured} samples for '{label}'")

            view = cv2.flip(frame, 1)
            for lms in result.hand_landmarks:
                for p in lms:
                    cv2.circle(view, (int((1 - p.x) * view.shape[1]), int(p.y * view.shape[0])), 3, (0, 255, 0), -1)
            status = "RECORDING" if capturing else "paused (SPACE to record)"
            cv2.putText(view, f"Label: {label}  [{idx + 1}/{len(args.labels)}]  {captured}/{args.samples}  {status}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(view, f"hands: {hands}  N=next P=prev Q=quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("ISL data collection", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                capturing = not capturing
                if capturing:
                    captured = 0
            if key == ord("n"):
                idx, captured, capturing = (idx + 1) % len(args.labels), 0, False
            if key == ord("p"):
                idx, captured, capturing = (idx - 1) % len(args.labels), 0, False
    finally:
        f.close()
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
    print(f"Saved to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
