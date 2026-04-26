"""
enroll_face.py — Register/Enroll a New Face (Embeddings Pipeline)
==================================================================
Captures face crops into ./known_faces/<name>/ and rebuilds
`face_embeddings.pkl` so results are compatible with `app.py`.
"""

import json
import os
import pickle
import sys
import time

import cv2

try:
    import face_recognition  # type: ignore
except Exception:
    face_recognition = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "face_embeddings.pkl")
LABELS_FILE = os.path.join(BASE_DIR, "labels.json")
CAMERA_INDEX = 1
NUM_CAPTURES = 20
MIN_SHARPNESS = 8

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def blur_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def train_embeddings():
    """Build embeddings from all saved faces (same format used by app.py)."""
    if face_recognition is None:
        print("[ERROR] face_recognition is not installed.")
        print("        pip install face-recognition")
        return False

    encodings = []
    names = []
    if not os.path.isdir(KNOWN_FACES_DIR):
        print("[ERROR] known_faces directory does not exist yet.")
        return False

    print("\n[INFO] Building embeddings from enrolled faces...")
    for person_name in sorted(os.listdir(KNOWN_FACES_DIR)):
        person_dir = os.path.join(KNOWN_FACES_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue
        count = 0
        for img_file in os.listdir(person_dir):
            if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(person_dir, img_file)
            bgr = cv2.imread(img_path)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb, model="hog")
            if not locs:
                continue
            embs = face_recognition.face_encodings(rgb, known_face_locations=locs, num_jitters=1)
            if not embs:
                continue
            encodings.append(embs[0])
            names.append(person_name)
            count += 1
        print(f"       - {person_name}: {count} embedding sample(s)")

    if not encodings:
        print("[ERROR] No valid face embeddings generated.")
        return False

    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump({"encodings": encodings, "names": names}, f)

    with open(LABELS_FILE, "w") as f:
        json.dump({"names": sorted(set(names))}, f, indent=2)

    print(f"[SUCCESS] Saved {len(encodings)} embeddings to: {EMBEDDINGS_FILE}")
    return True


def enroll():
    print("\n" + "=" * 56)
    print("   FACE ENROLLMENT SYSTEM")
    print("   (Embedding model, compatible with app.py)")
    print("=" * 56)

    if face_recognition is None:
        print("\n[ERROR] face_recognition is required.")
        print("        pip install face-recognition")
        sys.exit(1)

    name = input("\nEnter the person's name: ").strip()
    if not name:
        print("[ERROR] Name cannot be empty.")
        sys.exit(1)

    person_dir = os.path.join(KNOWN_FACES_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    existing = len([f for f in os.listdir(person_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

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
        print("[ERROR] Could not open any camera.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print(f"\n[INFO] Webcam opened. Capturing {NUM_CAPTURES} snapshots.")
    print("[INFO] Press 'c' to capture  |  'q' to quit early\n")
    captured = 0

    while captured < NUM_CAPTURES:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        display = cv2.flip(frame, 1)
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
        gray_eq = _clahe.apply(gray)
        mean_brightness = cv2.mean(gray)[0]
        if mean_brightness < 80:
            alpha = min(2.5, 120.0 / (mean_brightness + 1))
            gray_eq = cv2.convertScaleAbs(gray_eq, alpha=alpha, beta=20)
        faces_rect = face_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30)
        )

        for (x, y, w, h) in faces_rect:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(
            display,
            f"Enrolling: {name} | Captured: {captured}/{NUM_CAPTURES}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            display,
            "Press 'c' to capture  |  'q' to quit",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
        )
        cv2.imshow("Enroll Face", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("\n[INFO] Enrollment cancelled by user.")
            break
        if key != ord("c"):
            continue
        if len(faces_rect) == 0:
            print("  [!] No face detected. Try again.")
            continue
        if len(faces_rect) > 1:
            print("  [!] Multiple faces detected. Only one person should be in frame.")
            continue

        x, y, w, h = faces_rect[0]
        if blur_score(gray) < MIN_SHARPNESS:
            print("  [!] Frame too blurry. Hold still and try again.")
            continue
        pad = int(min(w, h) * 0.1)
        h_img, w_img = display.shape[:2]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)
        face_crop = display[y1:y2, x1:x2]
        if face_crop.size == 0:
            print("  [!] Invalid crop. Try again.")
            continue

        captured += 1
        img_num = existing + captured
        img_path = os.path.join(person_dir, f"{name}_{img_num}.jpg")
        cv2.imwrite(img_path, face_crop)
        print(f"  [OK] Snapshot {captured}/{NUM_CAPTURES} saved -> {img_path}")

    cap.release()
    cv2.destroyAllWindows()

    if captured > 0:
        print(f"\n[INFO] Captured {captured} image(s) for '{name}'.")
        train_embeddings()
    else:
        print("\n[INFO] No images captured. Enrollment aborted.")


if __name__ == "__main__":
    enroll()
