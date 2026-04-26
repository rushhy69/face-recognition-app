
import os
import cv2
import numpy as np
import time
import collections
import threading
import json
import pickle

# --- Configuration & Constants ---
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "face_embeddings.pkl")
LABELS_FILE     = os.path.join(BASE_DIR, "labels.json")

FACE_SIZE       = (160, 160)
CONFIDENCE_THR  = 0.48  # Raw distance threshold
NUM_CAPTURES    = 20
MIN_SHARPNESS   = 8.0   # Laplacian variance threshold

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# --- Preprocessing Utilities ---

def get_blur_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def align_face(image, eye_landmarks):
    """
    Rotates and scales the image so eyes are level and at fixed positions.
    eye_landmarks: (left_eye_center, right_eye_center) in absolute pixels.
    """
    if not eye_landmarks or len(eye_landmarks) < 2:
        return image
    
    l_eye, r_eye = eye_landmarks
    dY = r_eye[1] - l_eye[1]
    dX = r_eye[0] - l_eye[0]
    angle = np.degrees(np.arctan2(dY, dX))
    
    # Target distance between eyes is 35% of crop width
    dist = np.sqrt((dX ** 2) + (dY ** 2))
    desired_dist = FACE_SIZE[0] * 0.35
    scale = desired_dist / dist
    
    eyes_center = ((l_eye[0] + r_eye[0]) // 2, (l_eye[1] + r_eye[1]) // 2)
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
    
    # Adjust translation so eyes are at ~35% height
    tX = FACE_SIZE[0] * 0.5
    tY = FACE_SIZE[1] * 0.35
    M[0, 2] += (tX - eyes_center[0])
    M[1, 2] += (tY - eyes_center[1])
    
    aligned = cv2.warpAffine(image, M, FACE_SIZE, flags=cv2.INTER_CUBIC)
    return aligned

def get_multi_crops(frame, loc, jitter=0.08):
    """Generates 3 slightly varied crops (original, zoomed, offset) for voting."""
    top, right, bottom, left = loc
    h, w = bottom - top, right - left
    
    # 1. Original
    crops = [loc]
    
    # 2. Zoomed in (90% size)
    z_top = int(top + h*jitter)
    z_bottom = int(bottom - h*jitter)
    z_left = int(left + w*jitter)
    z_right = int(right - w*jitter)
    crops.append((z_top, z_right, z_bottom, z_left))
    
    # 3. Slightly offset
    o_top = int(top + h*jitter)
    o_bottom = int(bottom + h*jitter)
    crops.append((o_top, right, o_bottom, left))
    
    return crops

def advanced_preprocess(gray_face):
    """CLAHE + Noise Reduction."""
    face = cv2.resize(gray_face, FACE_SIZE, interpolation=cv2.INTER_CUBIC)
    face = _clahe.apply(face)
    face = cv2.GaussianBlur(face, (3, 3), 0)
    return face

# --- Recognition Logic ---

class AegisCore:
    def __init__(self):
        self.recognizer = None
        self.known_embeddings = []
        self.known_labels = []
        self.label_map = {}
        self._load_model()
        
        # Performance/Smoothing
        self._smoothers = {} # track_id -> PredictionSmoother
        
    def _load_model(self):
        if os.path.exists(EMBEDDINGS_FILE) and os.path.exists(LABELS_FILE):
            try:
                with open(EMBEDDINGS_FILE, "rb") as f:
                    self.known_embeddings, self.known_labels = pickle.load(f)
                with open(LABELS_FILE, "r") as f:
                    self.label_map = json.load(f)
                print(f"Loaded model with {len(self.known_embeddings)} embeddings")
            except Exception as e:
                print(f"Error loading model: {e}")

    def predict_multi_vote(self, frame, face_locations):
        """
        Runs recognition on 3 slightly varied crops and votes.
        face_locations: [(top, right, bottom, left)]
        """
        import face_recognition
        
        final_results = []
        for loc in face_locations:
            crops = get_multi_crops(frame, loc)
            votes = []
            dists = []
            
            # Recognition threshold (adaptive)
            # Use distance threshold 0.48 by default, but tighten if DB is small
            dist_thr = CONFIDENCE_THR if len(set(self.known_labels)) > 5 else 0.45

            for crop_loc in crops:
                encs = face_recognition.face_encodings(frame, known_face_locations=[crop_loc], num_jitters=1)
                if not encs or not self.known_embeddings:
                    votes.append("Unknown")
                    dists.append(1.0)
                    continue
                
                enc = encs[0]
                distances = face_recognition.face_distance(self.known_embeddings, enc)
                best_idx = np.argmin(distances)
                dist = distances[best_idx]
                
                if dist <= dist_thr:
                    votes.append(self.known_labels[best_idx])
                else:
                    votes.append("Unknown")
                dists.append(dist)
            
            # Voting
            counter = collections.Counter(votes)
            best_vote = counter.most_common(1)[0][0]
            avg_dist = sum(dists) / len(dists)
            
            final_results.append((best_vote, avg_dist))
            
        return final_results

    def get_subject_name(self, label_id):
        return self.label_map.get(str(label_id), "Unknown")

class PredictionSmoother:
    def __init__(self, window=8):
        self.window = window
        self._history = collections.deque(maxlen=window)

    def update(self, label, dist):
        self._history.append((label, dist))

    def get_stable(self):
        if not self._history:
            return "Unknown", 1.0
        counter = collections.Counter(l for l, d in self._history)
        best_label = counter.most_common(1)[0][0]
        # Average distance for this label
        dists = [d for l, d in self._history if l == best_label]
        return best_label, sum(dists) / len(dists)
