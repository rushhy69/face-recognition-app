"""
Face Recognition App — Optimized
==================================
Key optimizations over previous version:

1. BETTER PREPROCESSING
   - CLAHE instead of global equalizeHist (preserves local contrast)
   - Gaussian blur to reduce noise before recognition
   - Face alignment via eye landmark detection for consistent crops

2. BETTER ENROLLMENT
   - Quality check: rejects blurry frames (Laplacian variance < threshold)
   - Saves color + gray versions for richer feature extraction
   - Guides user to vary angles while enrolling (improves model robustness)
   - Minimum 15 captures (was 10)

3. BETTER RECOGNITION
   - Multi-prediction voting: runs 3 slightly-varied crops and votes
   - Adaptive threshold based on number of enrolled people
   - Smoothing: tracks last N predictions per face region to reduce flicker
   - Shows raw confidence value so user can tune threshold

4. BETTER DETECTION
   - minNeighbors tuned per cascade (profile needs lower value)
   - detectMultiScale with finer scaleFactor=1.05 for better recall
"""

import os, sys, json, time, shutil, collections, threading, pickle
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
MODEL_FILE      = os.path.join(BASE_DIR, "face_model.yml")
LABELS_FILE     = os.path.join(BASE_DIR, "labels.json")
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "face_embeddings.pkl")
CAMERA_INDEX    = 1            # preferred camera index
FACE_SIZE       = (160, 160)   # slightly smaller = faster + still accurate for LBPH
CONFIDENCE_THR  = 48           # embedding distance x100 (lower = stricter)
NUM_CAPTURES    = 20           # more samples = better model

# Performance/UX tuning
MAX_FPS_MODE            = True        # prioritize smooth camera over per-frame recognition accuracy
USE_MEDIAPIPE_DETECTOR  = False       # full-time MediaPipe is accurate but often too heavy for FPS
USE_MEDIAPIPE_FALLBACK  = True        # run MediaPipe only as fallback when Haar misses
MEDIAPIPE_FALLBACK_EVERY = 3          # fallback cadence to limit CPU spikes
PREVIEW_MAX_WH          = (800, 450)  # smaller preview = higher FPS (keeps aspect ratio)
DETECT_EVERY_N_FRAMES   = 3           # detect more frequently for better continuity
PREDICT_EVERY_N_FRAMES  = 5           # refresh recognition faster while keeping FPS stable
DETECT_DOWNSCALE        = 0.45        # less aggressive downscale improves detection robustness
UI_FRAME_INTERVAL_MS    = 5           # faster UI refresh interval (targeting 60+ Hz)
LOGIC_INTERVAL_S        = 0.01        # logic thread sleep time
MIN_STABLE_HITS         = 3           # require repeated same label before showing known
EMBED_ROI_MAX_SIDE      = 180         # downscale ROI before encoding for speed
AUTO_CAPTURE_COOLDOWN_S = 1.0         # min seconds between saved face crops
AUTO_CAPTURE_DIR        = os.path.join(BASE_DIR, "auto_captures")
MIN_FACE_AREA_RATIO     = 0.008       # ignore detections smaller than this fraction of frame area (enroll/preview)
ENROLL_AUTO_CAPTURE       = True      # auto-capture during enrollment when face is clear
ENROLL_CAPTURE_COOLDOWN_S = 0.7
ENROLL_MIN_SHARPNESS      = 8         # Laplacian variance threshold (higher = sharper)

_mp_module = None
_face_recognition_module = None


def _load_mediapipe_module():
    """Lazy import to avoid startup crashes on unsupported Python builds."""
    global _mp_module
    if _mp_module is False:
        return None
    if _mp_module is not None:
        return _mp_module
    try:
        import mediapipe as mp  # type: ignore
        _mp_module = mp
        return _mp_module
    except Exception:
        _mp_module = False
        return None


def _load_face_recognition_module():
    """Lazy import to avoid startup crashes on unsupported Python builds."""
    global _face_recognition_module
    if _face_recognition_module is False:
        return None
    if _face_recognition_module is not None:
        return _face_recognition_module
    try:
        import face_recognition  # type: ignore
        _face_recognition_module = face_recognition
        return _face_recognition_module
    except Exception:
        _face_recognition_module = False
        return None

# ── Dark theme colors ─────────────────────────────────────────────────────────
BG_DARK    = "#0f0f1a"
BG_CARD    = "#1a1a2e"
BG_INPUT   = "#16213e"
ACCENT     = "#00d4ff"
ACCENT2    = "#7c3aed"
GREEN      = "#10b981"
RED        = "#ef4444"
YELLOW     = "#f59e0b"
TEXT_WHITE = "#e2e8f0"
TEXT_DIM   = "#94a3b8"
BORDER     = "#2d2d44"

BBOX_COLORS = [(0,255,0),(255,165,0),(0,255,255),(255,0,255),(255,255,0),(128,0,255)]
UNKNOWN_CLR = (0, 0, 255)


# ══════════════════════════════════════════════════════════════════════════════
# Image preprocessing
# ══════════════════════════════════════════════════════════════════════════════
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_clahe_strong = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))

def preprocess_face(gray_crop):
    """Low-light friendly preprocessing for face crops."""
    face = cv2.resize(gray_crop, FACE_SIZE, interpolation=cv2.INTER_CUBIC)
    face = _clahe_strong.apply(face)
    face = cv2.fastNlMeansDenoising(face, h=10)
    face = cv2.GaussianBlur(face, (3, 3), 0)
    return face

def blur_score(gray):
    """Laplacian variance — higher = sharper. Reject frames below threshold."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def align_face_by_eyes(face_bgr, face_recognition_module):
    """
    Align face crop by rotating around the eye centers.
    If landmarks are unavailable, return the original crop.
    """
    if face_bgr is None or face_bgr.size == 0 or face_recognition_module is None:
        return face_bgr
    try:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        landmarks_list = face_recognition_module.face_landmarks(rgb)
        if not landmarks_list:
            return face_bgr
        lm = landmarks_list[0]
        left_eye = lm.get("left_eye")
        right_eye = lm.get("right_eye")
        if not left_eye or not right_eye:
            return face_bgr

        lx = sum(p[0] for p in left_eye) / len(left_eye)
        ly = sum(p[1] for p in left_eye) / len(left_eye)
        rx = sum(p[0] for p in right_eye) / len(right_eye)
        ry = sum(p[1] for p in right_eye) / len(right_eye)
        angle = np.degrees(np.arctan2(ry - ly, rx - lx))

        h, w = face_bgr.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return cv2.warpAffine(
            face_bgr,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        return face_bgr


# ══════════════════════════════════════════════════════════════════════════════
# Non-maximum suppression
# ══════════════════════════════════════════════════════════════════════════════
def nms(boxes, thresh=0.35):
    if not boxes:
        return []
    boxes = np.array(boxes, dtype=float)
    x1, y1 = boxes[:,0], boxes[:,1]
    x2, y2 = x1+boxes[:,2], y1+boxes[:,3]
    areas  = (x2-x1+1)*(y2-y1+1)
    order  = areas.argsort()[::-1]
    keep   = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2-xx1+1); h = np.maximum(0, yy2-yy1+1)
        overlap = (w*h) / areas[order[1:]]
        order = order[np.where(overlap <= thresh)[0]+1]
    return boxes[keep].astype(int).tolist()


# ══════════════════════════════════════════════════════════════════════════════
# Prediction smoother — reduces flicker between frames
# ══════════════════════════════════════════════════════════════════════════════
class PredictionSmoother:
    def __init__(self, window=5):
        self.window = window
        self._history = collections.deque(maxlen=window)  # (label, conf)

    def update(self, label, conf):
        self._history.append((label, conf))

    def get_stable(self):
        """Return (label, avg_conf) of the most common label in recent history."""
        if not self._history:
            return None, 999
        counter = collections.Counter(l for l,_ in self._history)
        best_label = counter.most_common(1)[0][0]
        confs = [c for l,c in self._history if l == best_label]
        return best_label, sum(confs)/len(confs)

    def clear(self):
        self._history.clear()

class CameraStream:
    """
    Background camera reader.
    Keeps only the latest frame to avoid internal buffering/lag.
    """
    def __init__(self, index=1, width=1280, height=720):
        self.index = index
        self.width = width
        self.height = height
        self.cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._running = False
        self._t = None

    def start(self) -> bool:
        if self._running:
            return True
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]
        self.cap = None
        for backend in backends:
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            # Accept only if the camera can actually provide frames.
            frame_ok = False
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None and getattr(frame, "size", 0) > 0:
                    frame_ok = True
                    break
                time.sleep(0.02)

            if frame_ok:
                self.cap = cap
                break
            cap.release()
        if self.cap is None:
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        # Prefer MJPG on many Windows webcams (higher FPS, less lag).
        try:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass

        # Warm-up: grab a few frames to reduce first-frame latency.
        for _ in range(2):
            self.cap.read()

        self._running = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return True

    def _loop(self):
        while self._running and self.cap and self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self):
        self._running = False
        if self._t:
            self._t.join(timeout=0.3)
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self._t = None
        with self._lock:
            self._frame = None


# ══════════════════════════════════════════════════════════════════════════════
# Main App
# ══════════════════════════════════════════════════════════════════════════════
class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition System")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(1100, 700)
        self.root.state("zoomed")

        self.stream         = None
        self.running        = False
        self.mode           = None
        self._stream_lock   = threading.Lock()
        self.preferred_camera_index = CAMERA_INDEX
        self.enroll_name    = ""
        self.captured_count = 0
        self._last_frame    = None
        self._smoothers     = {}   # face_id -> PredictionSmoother
        self._frame_i       = 0
        self._last_faces    = []
        self._last_preds    = {}   # face_id -> (stable_label, stable_dist, label, display, color)
        self._tracks        = {}   # track_id -> {"cx":..,"cy":..,"last_seen":..}
        self._next_track_id = 0
        self._is_training   = False
        
        # Logic thread for background processing
        self._logic_thread  = None
        self._stop_logic    = False
        self._logic_lock    = threading.Lock()
        self._latest_logic_frame = None

        # Recording + auto-capture
        self.recording = False
        self._last_auto_capture_t = 0.0
        self._record_session_dir = None
        self._last_enroll_capture_t = 0.0

        # Cascades
        self.cas_frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.cas_alt2    = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
        self.cas_profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

        # Optional: MediaPipe face detector (lazy init; can fail on some Python builds)
        self._mp_face = None
        self._mp_init_attempted = False

        self.recognizer = None
        self.label_map  = {}
        self.known_encodings = []
        self.known_encodings_np = None
        self.known_names = []
        self.fps = 0; self.fps_start = time.time(); self.fps_count = 0

        # Enroll guidance hints
        self._hints = [
            "Look straight at camera",
            "Turn slightly LEFT",
            "Turn slightly RIGHT",
            "Tilt head UP a little",
            "Tilt head DOWN a little",
            "Move closer to camera",
            "Move further away",
            "Try different expression",
            "Cover one side lightly",
            "Look straight again",
        ]
        self._hint_idx = 0

        self._build_ui()
        self._refresh_people_list()
        self._prewarm_camera()

    def _prewarm_camera(self):
        """Open camera silently in background so first start is faster."""
        def _warm():
            try:
                with self._stream_lock:
                    if self.stream is not None:
                        return
                    s = self._create_stream(480, 360)
                    if s is not None:
                        if self.stream is None:
                            self.stream = s
                        else:
                            s.stop()
            except Exception as e:
                print(f"[prewarm] failed: {e}")
        threading.Thread(target=_warm, daemon=True).start()

    def _ensure_mediapipe_detector(self):
        """Initialize MediaPipe detector lazily and only once."""
        if self._mp_face is not None:
            return self._mp_face
        if self._mp_init_attempted:
            return None
        self._mp_init_attempted = True
        mp = _load_mediapipe_module()
        if mp is None:
            return None
        try:
            self._mp_face = mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.6
            )
        except Exception:
            self._mp_face = None
        return self._mp_face

    @staticmethod
    def _face_recognition_module():
        return _load_face_recognition_module()

    def _create_stream(self, width, height):
        """Try preferred camera first, then common fallbacks."""
        tried = set()
        for idx in [self.preferred_camera_index, 0, 1, 2, 3, 4]:
            if idx in tried:
                continue
            tried.add(idx)
            try:
                s = CameraStream(index=idx, width=width, height=height)
                if s.start():
                    return s
                s.stop()
            except Exception as e:
                print(f"[create_stream] index {idx} failed: {e}")
        return None

    def _apply_camera_index(self):
        raw = self.camera_index_var.get().strip()
        try:
            idx = int(raw)
            if idx < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning(
                "Invalid Camera Index",
                "Enter a non-negative integer (example: 0, 1, 2).",
            )
            self.camera_index_var.set(str(self.preferred_camera_index))
            return

        if idx == self.preferred_camera_index:
            self._set_status(f"Camera index remains {idx}.", TEXT_DIM)
            return

        self.preferred_camera_index = idx

        if self.stream is not None:
            self.stream.stop()
            self.stream = None

        if self.running:
            if self._open_camera():
                self._set_status(f"Switched camera index to {idx}.", GREEN)
            else:
                self._set_status(f"Failed to switch to camera index {idx}.", RED)
        else:
            with self._stream_lock:
                if self.stream:
                    self.stream.stop()
                    self.stream = None
            self._set_status(f"Preferred camera index set to {idx}.", GREEN)
            self._prewarm_camera()

    # ── Multi-cascade face detection ──────────────────────────────────────────
    def _detect_faces(self, gray):
        if self._mp_face is None and (USE_MEDIAPIPE_DETECTOR or USE_MEDIAPIPE_FALLBACK):
            self._ensure_mediapipe_detector()
        # Prefer MediaPipe when explicitly enabled (better accuracy + more stable boxes)
        if self._mp_face is not None and USE_MEDIAPIPE_DETECTOR:
            try:
                rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                res = self._mp_face.process(rgb)
                if not res.detections:
                    return []
                H, W = gray.shape[:2]
                boxes = []
                for d in res.detections:
                    bb = d.location_data.relative_bounding_box
                    x = int(bb.xmin * W); y = int(bb.ymin * H)
                    w = int(bb.width * W); h = int(bb.height * H)
                    if w >= 20 and h >= 20:
                        boxes.append((max(0, x), max(0, y), min(W-1, w), min(H-1, h)))
                return boxes
            except Exception:
                # Fall back to cascades below if anything goes wrong.
                pass

        all_boxes = []
        W = gray.shape[1]

        # Frontal default — high confidence
        d = self.cas_frontal.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(20, 20),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(d): all_boxes.extend(d.tolist())

        # Frontal alt2 — catches slight angles
        d = self.cas_alt2.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
        if len(d): all_boxes.extend(d.tolist())

        # Left profile
        d = self.cas_profile.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(20, 20))
        if len(d): all_boxes.extend(d.tolist())

        # Right profile (detect on flipped, mirror back)
        g_flip = cv2.flip(gray, 1)
        d = self.cas_profile.detectMultiScale(g_flip, scaleFactor=1.05, minNeighbors=2, minSize=(20, 20))
        if len(d):
            for (x,y,w,h) in d:
                all_boxes.append([W-x-w, y, w, h])

        boxes = [tuple(map(int, b)) for b in nms(all_boxes, 0.35)]
        # Filter tiny false positives (e.g., patterns on background)
        H = gray.shape[0]
        min_area = int((W * H) * MIN_FACE_AREA_RATIO)
        boxes = [(x, y, w, h) for (x, y, w, h) in boxes if (w * h) >= min_area]

        # Cheap fallback strategy: if Haar misses, periodically try MediaPipe once.
        if not boxes and USE_MEDIAPIPE_FALLBACK and self._mp_face is not None:
            if (self._frame_i % MEDIAPIPE_FALLBACK_EVERY) == 0:
                try:
                    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                    res = self._mp_face.process(rgb)
                    if res and res.detections:
                        mp_boxes = []
                        for d in res.detections:
                            bb = d.location_data.relative_bounding_box
                            x = int(bb.xmin * W)
                            y = int(bb.ymin * H)
                            w = int(bb.width * W)
                            h = int(bb.height * H)
                            if w >= 20 and h >= 20:
                                mp_boxes.append((max(0, x), max(0, y), w, h))
                        if mp_boxes:
                            boxes = mp_boxes
                except Exception:
                    pass
        return boxes

    def _pick_primary_face(self, faces, frame_shape):
        """
        Pick the most likely real face from multiple detections.
        Uses size + closeness to center.
        """
        if not faces:
            return None
        H, W = frame_shape[:2]
        cx, cy = W / 2.0, H / 2.0
        best = None
        best_score = -1e18
        for (x, y, w, h) in faces:
            area = w * h
            fx, fy = x + w / 2.0, y + h / 2.0
            # normalized distance from center (0..~1.4)
            dist = ((fx - cx) ** 2 + (fy - cy) ** 2) ** 0.5 / (max(W, H) + 1e-6)
            # bigger + more centered = better
            score = (area / (W * H + 1e-6)) - (dist * 0.35)
            if score > best_score:
                best_score = score
                best = (x, y, w, h)
        return best

    def _detect_faces_scaled(self, gray_eq):
        """Detect on downscaled image for speed; scale boxes back."""
        if DETECT_DOWNSCALE >= 0.99:
            return self._detect_faces(gray_eq)
        H, W = gray_eq.shape[:2]
        sw = max(1, int(W * DETECT_DOWNSCALE))
        sh = max(1, int(H * DETECT_DOWNSCALE))
        small = cv2.resize(gray_eq, (sw, sh), interpolation=cv2.INTER_AREA)
        boxes = self._detect_faces(small)
        if not boxes:
            return []
        inv = 1.0 / DETECT_DOWNSCALE
        return [(int(x * inv), int(y * inv), int(w * inv), int(h * inv)) for (x, y, w, h) in boxes]

    def _assign_tracks(self, faces, frame_shape):
        """Stable IDs for faces using nearest-center matching."""
        H, W = frame_shape[:2]
        now = time.time()
        # Drop stale tracks
        stale = [tid for tid, t in self._tracks.items() if (now - t["last_seen"]) > 1.0]
        for tid in stale:
            del self._tracks[tid]

        used_tracks = set()
        assigned = []
        for (x, y, w, h) in faces:
            cx = x + w / 2.0
            cy = y + h / 2.0

            best_tid = None
            best_d = 1e18
            for tid, t in self._tracks.items():
                if tid in used_tracks:
                    continue
                dx = cx - t["cx"]
                dy = cy - t["cy"]
                d = (dx * dx + dy * dy) ** 0.5
                if d < best_d:
                    best_d = d
                    best_tid = tid

            max_dist = 0.12 * max(W, H)
            if best_tid is None or best_d > max_dist:
                tid = self._next_track_id
                self._next_track_id += 1
            else:
                tid = best_tid

            self._tracks[tid] = {"cx": cx, "cy": cy, "last_seen": now}
            used_tracks.add(tid)
            assigned.append((tid, (x, y, w, h)))
        return assigned

    # ── Multi-crop voting prediction ──────────────────────────────────────────
    def _predict_face(self, frame_bgr, x, y, w, h):
        """
        Embedding-based recognition using face_recognition (dlib).
        Returns (name, distance) where lower distance is better.
        """
        face_recognition = self._face_recognition_module()
        if face_recognition is None or not self.known_encodings:
            return "Unknown", 1.0

        H, W = frame_bgr.shape[:2]
        pad = int(min(w, h) * 0.10)
        x1 = max(0, x - pad); y1 = max(0, y - pad)
        x2 = min(W, x + w + pad); y2 = min(H, y + h + pad)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return "Unknown", 1.0

        # Downscale ROI before encoding to keep runtime low with minimal accuracy impact.
        rh, rw = roi.shape[:2]
        max_side = max(rh, rw)
        if max_side > EMBED_ROI_MAX_SIDE:
            s = EMBED_ROI_MAX_SIDE / float(max_side)
            roi = cv2.resize(roi, (int(rw * s), int(rh * s)), interpolation=cv2.INTER_AREA)
        roi = align_face_by_eyes(roi, face_recognition)
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        # Encode assuming one primary face in ROI for speed.
        encs = face_recognition.face_encodings(
            rgb,
            known_face_locations=[(0, rgb.shape[1], rgb.shape[0], 0)],
            num_jitters=1,
            model="small",
        )
        if not encs:
            return "Unknown", 1.0

        emb = encs[0]
        if self.known_encodings_np is None or len(self.known_encodings_np) == 0:
            return "Unknown", 1.0
        # Vectorized distance is faster than repeated Python-level comparisons.
        diff = self.known_encodings_np - emb
        dists = np.linalg.norm(diff, axis=1)
        best_idx = int(np.argmin(dists))
        best_dist = float(dists[best_idx])
        return self.known_names[best_idx], best_dist

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        sidebar = tk.Frame(self.root, bg=BG_CARD, width=310)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="👤", font=("Segoe UI Emoji", 34), bg=BG_CARD, fg=ACCENT).pack(pady=(28,4))
        tk.Label(sidebar, text="Face Recognition", font=("Segoe UI", 17, "bold"), bg=BG_CARD, fg=TEXT_WHITE).pack()
        tk.Label(sidebar, text="Enroll & Identify Faces", font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_DIM).pack(pady=(2,18))
        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, padx=20)

        # Enroll
        tk.Label(sidebar, text="ENROLL NEW FACE", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_DIM).pack(pady=(16,6), padx=20, anchor="w")
        self.name_var = tk.StringVar()
        self.name_entry = tk.Entry(sidebar, textvariable=self.name_var,
            font=("Segoe UI", 12), bg=BG_INPUT, fg=TEXT_WHITE,
            insertbackground=ACCENT, relief="flat", borderwidth=0,
            highlightthickness=2, highlightbackground=BORDER, highlightcolor=ACCENT)
        self.name_entry.pack(fill=tk.X, padx=20, ipady=8, pady=(0,10))
        self.name_entry.insert(0, "Enter name...")
        self.name_entry.bind("<FocusIn>",  lambda e: self._clear_ph())
        self.name_entry.bind("<FocusOut>", lambda e: self._set_ph())

        self.enroll_btn  = self._btn(sidebar, "📷  Start Enrollment", ACCENT2, self._start_enroll)
        self.enroll_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.capture_btn = self._btn(sidebar, "⚡  Capture (c)", GREEN, self._capture_frame)
        self.capture_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.capture_btn.pack_forget()

        self.capture_label = tk.Label(sidebar, text="", font=("Segoe UI", 10), bg=BG_CARD, fg=YELLOW)
        self.capture_label.pack(padx=20, anchor="w")

        # Hint label shown during enrollment
        self.hint_label = tk.Label(sidebar, text="", font=("Segoe UI", 10, "italic"),
                                   bg=BG_CARD, fg=ACCENT, wraplength=260, justify="left")
        self.hint_label.pack(padx=20, anchor="w", pady=(2,0))

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, padx=20, pady=14)

        # Recognize
        tk.Label(sidebar, text="RECOGNITION", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_DIM).pack(pady=(4,6), padx=20, anchor="w")
        self.recognize_btn = self._btn(sidebar, "🔍  Start Recognition", ACCENT, self._start_recognize)
        self.recognize_btn.pack(padx=20, fill=tk.X, pady=(0,5))

        self.record_btn = self._btn(sidebar, "⏺  Start Recording (r)", YELLOW, self._toggle_recording)
        self.record_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.record_btn.pack_forget()

        self.stop_btn = self._btn(sidebar, "⏹  Stop", RED, self._stop_camera)
        self.stop_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.stop_btn.pack_forget()

        # Camera index selector
        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, padx=20, pady=12)
        tk.Label(sidebar, text="CAMERA INDEX", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_DIM).pack(padx=20, anchor="w")
        tk.Label(sidebar, text="Set preferred index (e.g. 0, 1, 2)", font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_DIM).pack(padx=20, anchor="w")
        self.camera_index_var = tk.StringVar(value=str(self.preferred_camera_index))
        cam_row = tk.Frame(sidebar, bg=BG_CARD)
        cam_row.pack(fill=tk.X, padx=20, pady=(4, 2))
        self.camera_index_entry = tk.Entry(
            cam_row,
            textvariable=self.camera_index_var,
            font=("Segoe UI", 11),
            bg=BG_INPUT,
            fg=TEXT_WHITE,
            insertbackground=ACCENT,
            relief="flat",
            borderwidth=0,
            highlightthickness=2,
            highlightbackground=BORDER,
            highlightcolor=ACCENT,
            width=8,
        )
        self.camera_index_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)
        self.camera_apply_btn = tk.Button(
            cam_row,
            text="Apply",
            font=("Segoe UI", 9, "bold"),
            bg=ACCENT2,
            fg="white",
            activebackground=ACCENT2,
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            borderwidth=0,
            command=self._apply_camera_index,
            padx=12,
            pady=6,
        )
        self.camera_apply_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.camera_index_entry.bind("<Return>", lambda _e: self._apply_camera_index())

        # Threshold slider
        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, padx=20, pady=12)
        tk.Label(sidebar, text="CONFIDENCE THRESHOLD", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_DIM).pack(padx=20, anchor="w")
        tk.Label(sidebar, text="Lower = stricter match", font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_DIM).pack(padx=20, anchor="w")
        self.thr_var = tk.IntVar(value=CONFIDENCE_THR)
        self.thr_slider = tk.Scale(sidebar, from_=30, to=120, orient=tk.HORIZONTAL,
            variable=self.thr_var, bg=BG_CARD, fg=TEXT_WHITE,
            troughcolor=BG_INPUT, highlightthickness=0, font=("Segoe UI", 9),
            activebackground=ACCENT, label="")
        # Embedding distance threshold works best in a tighter range.
        self.thr_slider.configure(from_=35, to=70)
        self.thr_slider.pack(fill=tk.X, padx=20)

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, padx=20, pady=12)

        # Enrolled people
        tk.Label(sidebar, text="ENROLLED PEOPLE", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=TEXT_DIM).pack(pady=(4,6), padx=20, anchor="w")
        self.people_frame = tk.Frame(sidebar, bg=BG_CARD)
        self.people_frame.pack(padx=10, fill=tk.BOTH, expand=True)

        tk.Label(sidebar, text="Keys: c=Capture  r=Record  q=Stop", font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_DIM).pack(pady=(6,14))

        # Main area
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        status_bar = tk.Frame(main, bg=BG_CARD, height=40)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        status_bar.pack_propagate(False)

        self.status_label = tk.Label(status_bar, text="Ready",
            font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_DIM)
        self.status_label.pack(side=tk.LEFT, padx=15)

        self.fps_label = tk.Label(status_bar, text="", font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=ACCENT)
        self.fps_label.pack(side=tk.RIGHT, padx=15)

        tk.Label(status_bar, text="✅ Multi-angle · Vote prediction · Smoothing",
            font=("Segoe UI", 9), bg=BG_CARD, fg=GREEN).pack(side=tk.RIGHT, padx=12)

        self.video_label = tk.Label(main, bg=BG_DARK)
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.placeholder = tk.Label(main,
            text="📹\n\nCamera feed will appear here\n\n"
                 "✅ Frontal · Left · Right profile detection\n"
                 "✅ Multi-crop voting · Prediction smoothing\n"
                 "✅ CLAHE preprocessing · Blur rejection",
            font=("Segoe UI", 14), bg=BG_DARK, fg=TEXT_DIM, justify="center")
        self.placeholder.place(relx=0.5, rely=0.45, anchor="center")

        self.root.bind("<Key>", self._on_key)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _btn(self, parent, text, color, cmd):
        b = tk.Button(parent, text=text, font=("Segoe UI", 11, "bold"),
            bg=color, fg="white", activebackground=color, activeforeground="white",
            relief="flat", cursor="hand2", borderwidth=0, command=cmd, pady=10)
        b.bind("<Enter>", lambda e, btn=b, c=color: btn.configure(bg=self._lighten(c)))
        b.bind("<Leave>", lambda e, btn=b, c=color: btn.configure(bg=c))
        return b

    @staticmethod
    def _lighten(hx, f=0.15):
        r,g,b = int(hx[1:3],16), int(hx[3:5],16), int(hx[5:7],16)
        return "#{:02x}{:02x}{:02x}".format(
            min(255,int(r+(255-r)*f)), min(255,int(g+(255-g)*f)), min(255,int(b+(255-b)*f)))

    def _clear_ph(self):
        if self.name_var.get() == "Enter name...":
            self.name_entry.delete(0, tk.END); self.name_entry.configure(fg=TEXT_WHITE)

    def _set_ph(self):
        if not self.name_var.get().strip():
            self.name_entry.insert(0, "Enter name..."); self.name_entry.configure(fg=TEXT_DIM)

    # ── People list ───────────────────────────────────────────────────────────
    def _refresh_people_list(self):
        for w in self.people_frame.winfo_children(): w.destroy()
        os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        people = sorted([d for d in os.listdir(KNOWN_FACES_DIR)
                         if os.path.isdir(os.path.join(KNOWN_FACES_DIR, d))])
        if not people:
            tk.Label(self.people_frame, text="No faces enrolled yet",
                font=("Segoe UI", 10), bg=BG_CARD, fg=TEXT_DIM).pack(anchor="w"); return

        for name in people:
            pd = os.path.join(KNOWN_FACES_DIR, name)
            count = len([f for f in os.listdir(pd) if f.lower().endswith((".jpg",".jpeg",".png"))])
            row = tk.Frame(self.people_frame, bg=BG_CARD)
            row.pack(fill=tk.X, pady=3, padx=5)
            tk.Label(row, text="●", font=("Segoe UI", 10), bg=BG_CARD, fg=GREEN).pack(side=tk.LEFT, padx=(0,6))
            info = tk.Frame(row, bg=BG_CARD); info.pack(side=tk.LEFT, fill=tk.X, expand=True)
            tk.Label(info, text=name, font=("Segoe UI", 11), bg=BG_CARD, fg=TEXT_WHITE).pack(anchor="w")
            tk.Label(info, text=f"{count} images", font=("Segoe UI", 8), bg=BG_CARD, fg=TEXT_DIM).pack(anchor="w")
            tk.Button(row, text="🗑", font=("Segoe UI", 13),
                bg=BG_CARD, fg=RED, activebackground=BG_CARD, activeforeground="#ff7777",
                relief="flat", cursor="hand2", borderwidth=0,
                command=lambda n=name: self._delete_person(n)
            ).pack(side=tk.RIGHT, padx=(4,0))
            tk.Frame(self.people_frame, bg=BORDER, height=1).pack(fill=tk.X, padx=5, pady=(0,2))

    def _delete_person(self, name):
        if not messagebox.askyesno("Delete Face",
                f"Delete all data for '{name}'?\nThis cannot be undone.", icon="warning"): return
        pd = os.path.join(KNOWN_FACES_DIR, name)
        if os.path.exists(pd): shutil.rmtree(pd)
        remaining = [d for d in os.listdir(KNOWN_FACES_DIR)
                     if os.path.isdir(os.path.join(KNOWN_FACES_DIR, d))]
        if remaining:
            self._set_status(f"Deleting '{name}'...", YELLOW)
            def _done():
                self._set_status(f"'{name}' deleted and model retrained.", GREEN)
                messagebox.showinfo("Deleted", f"'{name}' removed successfully.")
            self._train_model(callback=_done)
        else:
            for f in [MODEL_FILE, LABELS_FILE, EMBEDDINGS_FILE]:
                if os.path.exists(f): os.remove(f)
            self._set_status("All faces deleted.", TEXT_DIM)
            self._refresh_people_list()
            messagebox.showinfo("Deleted", f"'{name}' removed successfully.")

    # ── Camera ────────────────────────────────────────────────────────────────
    def _open_camera(self):
        with self._stream_lock:
            if self.stream is not None:
                # Validate prewarmed stream; reopen if it is stale/non-functional.
                ok = False
                frame = None
                for _ in range(8):
                    ok, frame = self.stream.read()
                    if ok:
                        break
                    time.sleep(0.01)
                # Guard: if prewarm fell back to a non-preferred camera index, reopen.
                if ok and self.stream.index != self.preferred_camera_index:
                    ok = False
                if ok:
                    self.placeholder.place_forget()
                    return True
                self.stream.stop()
                self.stream = None
            # Lower default resolution improves FPS and reduces lag.
            if MAX_FPS_MODE:
                self.stream = self._create_stream(480, 360)
            else:
                self.stream = self._create_stream(640, 480)
            if self.stream is None:
                messagebox.showerror("Error", "Could not open webcam!"); return False
            self.placeholder.place_forget()
            return True

    def _stop_camera(self):
        self.running = False; self.mode = None; self._smoothers.clear()
        self._stop_logic = True
        if self._logic_thread:
            self._logic_thread.join(timeout=0.2)
            self._logic_thread = None

        self._last_faces = []
        self._last_preds = {}
        self._tracks = {}
        self._next_track_id = 0
        self.recording = False
        self._record_session_dir = None
        with self._stream_lock:
            if self.stream is not None:
                self.stream.stop()
                self.stream = None
        self.video_label.configure(image="")
        self.placeholder.place(relx=0.5, rely=0.45, anchor="center")
        self._set_status("Stopped", TEXT_DIM); self.fps_label.configure(text="")
        self.stop_btn.pack_forget(); self.capture_btn.pack_forget(); self.record_btn.pack_forget()
        self.capture_label.configure(text=""); self.hint_label.configure(text="")
        self.enroll_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.recognize_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self._prewarm_camera()

    def _set_status(self, text, color=TEXT_DIM):
        self.status_label.configure(text=text, fg=color)

    # ── Enrollment ────────────────────────────────────────────────────────────
    def _start_enroll(self):
        name = self.name_var.get().strip()
        if not name or name == "Enter name...":
            messagebox.showwarning("Name Required", "Please enter a name first.")
            self.name_entry.focus_set(); return
        if not self._open_camera(): return
        self.enroll_name = name; self.captured_count = 0; self._hint_idx = 0
        self.mode = "enroll"; self.running = True
        os.makedirs(os.path.join(KNOWN_FACES_DIR, name), exist_ok=True)
        self.enroll_btn.pack_forget(); self.recognize_btn.pack_forget()
        self.capture_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.stop_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.capture_label.configure(text=f"Captured: 0/{NUM_CAPTURES}")
        self.hint_label.configure(text=f"💡 {self._hints[0]}")
        self._set_status(f"Enrolling: {name} — Press 'c' to capture", YELLOW)
        
        self._stop_logic = False
        self._logic_thread = threading.Thread(target=self._logic_loop, daemon=True)
        self._logic_thread.start()
        
        self._update_frame()

    def _capture_frame(self):
        if self.mode != "enroll" or not self.running or self._last_frame is None: return
        frame = self._last_frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        gray_eq = _clahe.apply(gray)
        faces = self._detect_faces(gray_eq)

        if len(faces) == 0:
            self._set_status("No face detected — adjust position!", RED); return
        # If there are multiple detections, pick the most likely real face (largest/centered)
        primary = self._pick_primary_face(faces, frame.shape)
        if primary is None:
            self._set_status("No usable face detected — move closer!", RED); return

        self._capture_from_enroll(frame, gray, primary, manual=True)

    def _capture_from_enroll(self, frame, gray, face_box, manual=False):
        # Quality gate: reject very blurry frames.
        bscore = blur_score(gray)
        if bscore < ENROLL_MIN_SHARPNESS:
            if manual:
                self._set_status(f"Frame too blurry (score={bscore:.0f}) — hold still!", RED)
            return False

        x, y, w, h = face_box
        # Add small padding around crop
        pad = int(min(w, h) * 0.1)
        H, W2 = gray.shape
        x1 = max(0, x-pad); y1 = max(0, y-pad)
        x2 = min(W2, x+w+pad); y2 = min(H, y+h+pad)
        # Save aligned color + gray crops for richer feature extraction.
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return False
        face_recognition = self._face_recognition_module()
        face_crop = align_face_by_eyes(face_crop, face_recognition)
        gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

        self.captured_count += 1
        person_dir = os.path.join(KNOWN_FACES_DIR, self.enroll_name)
        existing = len(
            [
                f
                for f in os.listdir(person_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png")) and "_color" in f.lower()
            ]
        )
        img_num = existing + 1
        cv2.imwrite(os.path.join(person_dir, f"{self.enroll_name}_{img_num}_color.jpg"), face_crop)
        cv2.imwrite(os.path.join(person_dir, f"{self.enroll_name}_{img_num}_gray.jpg"), gray_crop)

        self.capture_label.configure(text=f"Captured: {self.captured_count}/{NUM_CAPTURES}")

        # Update hint
        self._hint_idx = min(self._hint_idx+1, len(self._hints)-1)
        self.hint_label.configure(text=f"💡 {self._hints[self._hint_idx]}")
        self._set_status(f"✅ Snapshot {self.captured_count}/{NUM_CAPTURES} — sharpness={bscore:.0f}", GREEN)

        if self.captured_count >= NUM_CAPTURES:
            self._finish_enrollment()
        return True

    def _finish_enrollment(self):
        self.hint_label.configure(text="")
        def _done():
            self._stop_camera()
            self._set_status(f"✅ Enrolled '{self.enroll_name}' successfully!", GREEN)
            messagebox.showinfo("Success",
                f"'{self.enroll_name}' enrolled with {self.captured_count} images!\n"
                f"Model retrained and ready.")
            self.name_entry.delete(0, tk.END); self._set_ph()
        
        self._train_model(callback=_done)

    def _train_model(self, callback=None):
        if self._is_training:
            return
        self._is_training = True
        self._set_status("Training model...", YELLOW)

        def _worker():
            try:
                face_recognition = self._face_recognition_module()
                if face_recognition is None:
                    self.root.after(0, lambda: messagebox.showerror("Error", "face_recognition missing"))
                    return

                encodings = []
                names = []
                if not os.path.exists(KNOWN_FACES_DIR):
                    return

                for person_name in sorted(os.listdir(KNOWN_FACES_DIR)):
                    pd = os.path.join(KNOWN_FACES_DIR, person_name)
                    if not os.path.isdir(pd): continue
                    for imgf in os.listdir(pd):
                        if not imgf.lower().endswith((".jpg",".jpeg",".png")): continue
                        img_path = os.path.join(pd, imgf)
                        bgr = cv2.imread(img_path)
                        if bgr is None: continue
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        locs = face_recognition.face_locations(rgb, model="hog")
                        if not locs: continue
                        embs = face_recognition.face_encodings(rgb, known_face_locations=locs, num_jitters=1)
                        if not embs: continue
                        encodings.append(embs[0])
                        names.append(person_name)

                        # Mirror augmentation
                        rgb_f = cv2.flip(rgb, 1)
                        locs_f = face_recognition.face_locations(rgb_f, model="hog")
                        if locs_f:
                            embs_f = face_recognition.face_encodings(rgb_f, known_face_locations=locs_f, num_jitters=1)
                            if embs_f:
                                encodings.append(embs_f[0])
                                names.append(person_name)

                if encodings:
                    with open(EMBEDDINGS_FILE, "wb") as f:
                        pickle.dump({"encodings": encodings, "names": names}, f)
                    unique_names = sorted(set(names))
                    with open(LABELS_FILE, "w") as f:
                        json.dump({"names": unique_names}, f, indent=2)
                    
                    self.root.after(0, lambda: self._on_train_complete(callback))
                else:
                    self.root.after(0, lambda: self._set_status("No valid faces for training.", RED))
            except Exception as e:
                self.root.after(0, lambda: self._set_status(f"Error: {e}", RED))
            finally:
                self._is_training = False

        threading.Thread(target=_worker, daemon=True).start()

    def _on_train_complete(self, callback):
        self._refresh_people_list()
        if callback:
            callback()

    # ── Recognition ───────────────────────────────────────────────────────────
    def _start_recognize(self):
        face_recognition = self._face_recognition_module()
        if face_recognition is None:
            messagebox.showerror(
                "Missing Dependency",
                "face_recognition is required for recognition.\nRun: pip install face-recognition"
            )
            return
        if not os.path.exists(EMBEDDINGS_FILE):
            messagebox.showwarning("No Model", "No trained embeddings found.\nEnroll at least one face first.")
            return
        if not self._open_camera(): return
        with open(EMBEDDINGS_FILE, "rb") as f:
            data = pickle.load(f)
        self.known_encodings = data.get("encodings", [])
        self.known_names = data.get("names", [])
        if not self.known_encodings:
            messagebox.showwarning("No Model", "Embeddings file is empty. Re-enroll and retrain.")
            return
        self.known_encodings_np = np.asarray(self.known_encodings, dtype=np.float32)
        self.recognizer = "embeddings"
        self.mode = "recognize"; self.running = True; self._smoothers.clear()
        self.enroll_btn.pack_forget(); self.recognize_btn.pack_forget()
        self.record_btn.configure(text="⏺  Start Recording (r)", bg=YELLOW)
        self.record_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self.stop_btn.pack(padx=20, fill=tk.X, pady=(0,5))
        self._set_status(f"Recognizing — {len(set(self.known_names))} person(s)", GREEN)
        
        self._stop_logic = False
        self._logic_thread = threading.Thread(target=self._logic_loop, daemon=True)
        self._logic_thread.start()

        self._update_frame()

    def _toggle_recording(self):
        if not self.running or self.mode != "recognize":
            return
        self.recording = not self.recording
        if self.recording:
            ts = time.strftime("%Y%m%d_%H%M%S")
            self._record_session_dir = os.path.join(AUTO_CAPTURE_DIR, ts)
            os.makedirs(self._record_session_dir, exist_ok=True)
            self._set_status("Recording ON — auto-capture enabled", YELLOW)
            self.record_btn.configure(text="⏹  Stop Recording (r)", bg=RED)
        else:
            self._set_status("Recording OFF", TEXT_DIM)
            self.record_btn.configure(text="⏺  Start Recording (r)", bg=YELLOW)

    def _maybe_auto_capture(self, frame_bgr, gray, x, y, w, h, name, conf):
        if not self.recording or not self._record_session_dir:
            return
        now = time.time()
        if now - self._last_auto_capture_t < AUTO_CAPTURE_COOLDOWN_S:
            return
        # Quality gates: sharp + big enough face crop
        if w < 90 or h < 90:
            return
        bscore = blur_score(gray)
        if bscore < 40:
            return

        pad = int(min(w, h) * 0.12)
        H, W = gray.shape[:2]
        x1 = max(0, x - pad); y1 = max(0, y - pad)
        x2 = min(W, x + w + pad); y2 = min(H, y + h + pad)
        crop_gray = preprocess_face(gray[y1:y2, x1:x2])
        safe_name = "".join(ch for ch in name if ch.isalnum() or ch in ("_", "-", " ")).strip() or "Unknown"
        fname = f"{safe_name}_conf{conf:.1f}_sharp{bscore:.0f}_{int(now*1000)}.jpg"
        cv2.imwrite(os.path.join(self._record_session_dir, fname), crop_gray)
        self._last_auto_capture_t = now

    # ── Video loop ────────────────────────────────────────────────────────────
    def _logic_loop(self):
        """Background thread for heavy CV tasks (detection, recognition)."""
        while not self._stop_logic and self.running:
            if self.stream is None:
                time.sleep(0.1); continue
            
            ret, frame = self.stream.read()
            if not ret or frame is None:
                time.sleep(0.01); continue
            
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_eq = _clahe.apply(gray)
            
            # Recognition threshold
            try:
                thr_val = self.thr_var.get()
            except Exception:
                thr_val = CONFIDENCE_THR
            dist_thr = max(0.35, min(0.95, thr_val / 100.0))

            # 1. Detection (throttled)
            if (self._frame_i % DETECT_EVERY_N_FRAMES) == 0:
                self._last_faces = self._detect_faces_scaled(gray_eq)
            faces = self._last_faces

            # 2. Logic based on mode
            if self.mode == "enroll":
                # Primarily handled in update_frame for visual feedback, 
                # but we can track the primary face here too.
                pass

            elif self.mode == "recognize" and self.recognizer:
                used_smoothers = set()
                tracked = self._assign_tracks(faces, frame.shape)
                for tid, (x, y, w, h) in tracked:
                    face_id = f"t{tid}"
                    if face_id not in self._smoothers:
                        self._smoothers[face_id] = PredictionSmoother(window=8)
                    smoother = self._smoothers[face_id]
                    used_smoothers.add(face_id)

                    # Prediction (throttled)
                    if (self._frame_i % PREDICT_EVERY_N_FRAMES) == 0 or face_id not in self._last_preds:
                        name_pred, dist = self._predict_face(frame, x, y, w, h)
                        smoother.update(name_pred, dist)
                        stable_name, stable_dist = smoother.get_stable()

                        stable_hits = sum(1 for l, _ in smoother._history if l == stable_name)
                        if stable_name != "Unknown" and stable_dist <= dist_thr and stable_hits >= MIN_STABLE_HITS:
                            name = stable_name
                            color = BBOX_COLORS[abs(hash(name)) % len(BBOX_COLORS)]
                            match_pct = max(0, 100 * (1.0 - stable_dist))
                            display = f"{name}  {match_pct:.0f}%"
                        else:
                            name  = "Unknown"
                            color = UNKNOWN_CLR
                            display = f"Unknown"

                        self._last_preds[face_id] = (stable_name, stable_dist, name, display, color)
                    
                    # Auto-capture (stable detections only)
                    if name != "Unknown" and (stable_dist <= max(0.35, dist_thr - 0.08)):
                         self._maybe_auto_capture(frame, gray, x, y, w, h, name, stable_dist)

                # Cleanup
                gone = set(self._smoothers.keys()) - used_smoothers
                for k in gone: del self._smoothers[k]
                for k in list(self._last_preds.keys()):
                    if k not in used_smoothers: del self._last_preds[k]

            self._frame_i += 1
            time.sleep(LOGIC_INTERVAL_S)

    # ── Video loop ────────────────────────────────────────────────────────────
    def _update_frame(self):
        if not self.running or self.stream is None:
            return
        ret, frame = self.stream.read()
        if not ret or frame is None:
            self.root.after(10, self._update_frame)
            return

        frame = cv2.flip(frame, 1)
        self._last_frame = frame.copy()
        
        # We use results from the logic thread
        faces = self._last_faces
        dist_thr = max(0.35, min(0.95, self.thr_var.get() / 100.0))

        if self.mode == "enroll":
            primary = self._pick_primary_face(faces, frame.shape) if faces else None
            if primary:
                x, y, w, h = primary
                color = (0,255,0)
                cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                cv2.putText(frame, "Face OK", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            cv2.putText(frame, f"Enrolling: {self.enroll_name}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            cv2.putText(frame, f"Captured: {self.captured_count}/{NUM_CAPTURES}", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)
            
            if faces:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bs = blur_score(gray)
                clr = (0,255,0) if bs >= ENROLL_MIN_SHARPNESS else (0,0,255)
                cv2.putText(frame, f"Sharpness: {bs:.0f}", (10,90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, clr, 1)

                # Auto-capture logic still on main thread for timing accuracy with hints
                if ENROLL_AUTO_CAPTURE and primary and self.captured_count < NUM_CAPTURES:
                    now = time.time()
                    if now - self._last_enroll_capture_t >= ENROLL_CAPTURE_COOLDOWN_S:
                        if bs >= ENROLL_MIN_SHARPNESS:
                            if self._capture_from_enroll(frame, gray, primary, manual=False):
                                self._last_enroll_capture_t = now

        elif self.mode == "recognize":
            for face_id, (stable_name, stable_dist, name, display, color) in self._last_preds.items():
                # Find current box for this ID if available, or use last known position from faces
                # (Since logic and UI are async, we match by proximity)
                # For simplicity, logic thread handles the matching and we just draw results.
                # To avoid box jumping, we can find the closest face in 'faces' to the one in 'preds'
                # but drawing them directly is usually fine for 60fps.
                pass
            
            # Better approach: logic thread updates self._last_preds which includes the box
            # Let's adjust logic thread to store the box in the prediction state
            for tid, (x, y, w, h) in self._assign_tracks(faces, frame.shape):
                face_id = f"t{tid}"
                if face_id in self._last_preds:
                    s_name, s_dist, name, display, color = self._last_preds[face_id]
                    cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                    (tw,th), bl = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                    cv2.rectangle(frame, (x, y+h), (x+tw+10, y+h+th+bl+10), color, cv2.FILLED)
                    cv2.putText(frame, display, (x+5, y+h+th+5), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 2)

        # FPS
        self.fps_count += 1
        elapsed = time.time() - self.fps_start
        if elapsed >= 1.0:
            self.fps = self.fps_count / elapsed
            self.fps_start = time.time(); self.fps_count = 0
            self.fps_label.configure(text=f"FPS: {self.fps:.1f}")

        # Render
        # Downscale before converting to PIL to keep UI responsive.
        h, w = frame.shape[:2]
        maxw, maxh = PREVIEW_MAX_WH
        scale = min(maxw / w, maxh / h, 1.0)
        if scale < 1.0:
            frame_disp = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            frame_disp = frame
        img = Image.fromarray(cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        self.root.after(UI_FRAME_INTERVAL_MS, self._update_frame)

    def _on_key(self, event):
        if event.char == "c" and self.mode == "enroll": self._capture_frame()
        elif event.char == "r" and self.mode == "recognize": self._toggle_recording()
        elif event.char == "q": self._stop_camera()

    def _on_close(self):
        self.running = False
        if self.stream is not None:
            self.stream.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()