# Face Recognition App - Optimized

Real-time face enrollment and recognition with a desktop UI, optimized for smooth preview and robust matching on CPU.

## Features

- **Optimized preprocessing**: CLAHE, denoising, and Gaussian blur for low-light stability.
- **Eye-based face alignment**: enrollment and recognition crops are aligned using eye landmarks when available.
- **Quality-gated enrollment**: blurry frames are rejected using Laplacian sharpness checks.
- **Richer enrollment data**: saves both aligned color and grayscale face crops.
- **Robust recognition**: embedding matching with multi-crop voting, adaptive thresholding, and temporal smoothing.
- **Multi-angle detection**: frontal + profile Haar cascades with optional MediaPipe fallback.
- **Camera index selector in UI**: set preferred camera index from the sidebar and apply without code edits.

## Tech Stack

- Python 3.8+
- OpenCV (`opencv-python`, `opencv-contrib-python`)
- `face_recognition` (dlib embeddings)
- MediaPipe (optional fallback detector)
- Tkinter + Pillow (desktop UI)
- NumPy

## Project Structure

```text
Face recogniton/
├── app.py               # Main optimized desktop application
├── enroll_face.py       # Standalone CLI enrollment
├── recognize.py         # Standalone CLI recognition
├── requirements.txt
├── README.md
├── known_faces/         # gitignored: enrolled face images
├── face_embeddings.pkl  # gitignored: embedding database
├── labels.json          # gitignored: enrolled names
└── face_model.yml       # gitignored: legacy/generated artifact
```

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the app:

```bash
python app.py
```

## Using the App

### Enrollment

1. Enter a person name.
2. Set camera index if needed (e.g. Camo) in the **CAMERA INDEX** control and click **Apply**.
3. Click **Start Enrollment**.
4. Follow hints (left/right/up/down, distance changes).
5. Capture manually (`c`) or use auto-capture; blurry frames are skipped.
6. After `NUM_CAPTURES` (default 20), embeddings are retrained automatically.

Enrollment writes aligned pairs per shot:
- `*_color.jpg`
- `*_gray.jpg`

### Recognition

1. Click **Start Recognition**.
2. Adjust **Confidence Threshold** slider (lower is stricter).
3. Optional: start/stop recording with `r`.
4. Stop with `q` or the **Stop** button.

## CLI Scripts

- Enroll via CLI:

```bash
python enroll_face.py
```

- Recognize via CLI:

```bash
python recognize.py
```

## Important Configuration (`app.py`)

- `CAMERA_INDEX`: default preferred camera index.
- `NUM_CAPTURES`: enrollment sample count.
- `ENROLL_MIN_SHARPNESS`: blur rejection threshold.
- `CONFIDENCE_THR`: default recognition threshold.
- `DETECT_DOWNSCALE`: detection speed/accuracy tradeoff.
- `USE_MEDIAPIPE_FALLBACK`: enables detector fallback when cascades miss.

## Notes

- This is a **desktop Tkinter app**, not a web app.
- Camo/virtual cameras on Windows work best with the explicit backend handling already in `app.py`.
