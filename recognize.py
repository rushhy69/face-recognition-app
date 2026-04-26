"""
recognize.py — Real-Time Face Recognition (Embeddings Pipeline)
================================================================
Uses `face_embeddings.pkl` and `face_recognition`, matching app.py.
"""

import os
import pickle
import sys
import time

import cv2
import numpy as np

try:
    import face_recognition  # type: ignore
except Exception:
    face_recognition = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "face_embeddings.pkl")
CAMERA_INDEX = 1
CONFIDENCE_THR = 0.48  # embedding distance threshold (lower = stricter)
DETECT_EVERY_N = 3

COLORS = [
    (0, 255, 0),
    (255, 165, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (128, 0, 255),
]
UNKNOWN_COLOR = (0, 0, 255)

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def get_color_for_name(name: str) -> tuple:
    return COLORS[abs(hash(name)) % len(COLORS)]


def predict_face(frame_bgr, known_encodings_np, known_names, x, y, w, h):
    """Return (name, best_distance)."""
    if face_recognition is None or len(known_encodings_np) == 0:
        return "Unknown", 1.0
    pad = int(min(w, h) * 0.10)
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return "Unknown", 1.0
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    encs = face_recognition.face_encodings(
        rgb,
        known_face_locations=[(0, rgb.shape[1], rgb.shape[0], 0)],
        num_jitters=1,
        model="small",
    )
    if not encs:
        return "Unknown", 1.0
    emb = encs[0]
    dists = np.linalg.norm(known_encodings_np - emb, axis=1)
    best_idx = int(np.argmin(dists))
    return known_names[best_idx], float(dists[best_idx])


def recognize():
    print("\n" + "=" * 56)
    print("   REAL-TIME FACE RECOGNITION")
    print("   (Embedding model, compatible with app.py)")
    print("=" * 56)

    if face_recognition is None:
        print("\n[ERROR] face_recognition is required.")
        print("        pip install face-recognition")
        sys.exit(1)

    if not os.path.exists(EMBEDDINGS_FILE):
        print("\n[ERROR] Embeddings file not found. Enroll faces first:")
        print("        python enroll_face.py")
        sys.exit(1)

    with open(EMBEDDINGS_FILE, "rb") as f:
        data = pickle.load(f)
    known_encodings = data.get("encodings", [])
    known_names = data.get("names", [])
    if not known_encodings:
        print("\n[ERROR] Embeddings file is empty. Re-enroll faces.")
        sys.exit(1)
    known_encodings_np = np.asarray(known_encodings, dtype=np.float32)

    print(f"\n[INFO] Loaded {len(known_encodings)} embedding samples.")
    print(f"[INFO] Enrolled persons: {len(set(known_names))}")

    opened = False
    cap = None
    for idx in [CAMERA_INDEX, 0, 1, 2]:
        for backend in ([cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]):
            trial = cv2.VideoCapture(idx, backend)
            ok, frame = trial.read() if trial.isOpened() else (False, None)
            if ok and frame is not None and frame.size > 0:
                cap = trial
                opened = True
                break
            trial.release()
        if opened:
            break
    if not opened or cap is None:
        print("\n[ERROR] Could not open any camera.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    print(f"\n[INFO] Webcam opened. Match threshold: {CONFIDENCE_THR:.2f}")
    print("[INFO] Press 'q' to quit.\n")

    fps = 0.0
    fps_start = time.time()
    fps_frame_cnt = 0
    last_faces = []  # keep consistent iterable type across throttled frames
    frame_i = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_eq = _clahe.apply(gray)
        mean_brightness = cv2.mean(gray)[0]
        if mean_brightness < 80:
            alpha = min(2.5, 120.0 / (mean_brightness + 1))
            gray_eq = cv2.convertScaleAbs(gray_eq, alpha=alpha, beta=20)

        frame_i += 1
        if frame_i % DETECT_EVERY_N == 0:
            detected = face_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.03,
                minNeighbors=3,
                minSize=(20, 20),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            last_faces = detected.tolist() if len(detected) else []
        faces_rect = last_faces

        for (x, y, w, h) in faces_rect:
            name_pred, dist = predict_face(frame, known_encodings_np, known_names, x, y, w, h)
            if dist <= CONFIDENCE_THR:
                name = name_pred
                color = get_color_for_name(name)
                match_pct = max(0.0, 100 * (1.0 - dist))
                conf_text = f"{match_pct:.0f}%"
            else:
                name = "Unknown"
                color = UNKNOWN_COLOR
                conf_text = ""

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            display_text = f"{name} {conf_text}".strip()
            (tw, th), baseline = cv2.getTextSize(
                display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                frame,
                (x, y + h),
                (x + tw + 12, y + h + th + baseline + 10),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                frame,
                display_text,
                (x + 6, y + h + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )

        fps_frame_cnt += 1
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            fps = fps_frame_cnt / elapsed
            fps_start = time.time()
            fps_frame_cnt = 0

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Faces: {len(faces_rect)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Recognition stopped.")


if __name__ == "__main__":
    recognize()
