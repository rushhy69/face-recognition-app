
import os
import cv2
import time
import base64
import json
import threading
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from core_logic import AegisCore, get_blur_score, PredictionSmoother

app = FastAPI()
core = AegisCore()

# --- Shared State ---
class SystemState:
    def __init__(self):
        self.identifications_today = 0
        self.new_enrolled = 0
        self.active_alerts = 0
        self.is_scanning = True
        self.current_fps = 0
        self.latest_frame = None
        self.latest_face_locations = []
        self.latest_predictions = []
        self._lock = threading.Lock()
        self._seen_ids = set() # Track unique IDs per session

state = SystemState()

# --- Camera Processing Thread ---
def camera_worker():
    import face_recognition
    cap = cv2.VideoCapture(1) # Using index 1 as per app.py
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    frame_count = 0
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue
            
        frame = cv2.flip(frame, 1)
        
        # Performance monitoring
        frame_count += 1
        if time.time() - start_time >= 1.0:
            state.current_fps = frame_count
            frame_count = 0
            start_time = time.time()

        # Detection logic
        # For performance, we don't detect every frame
        if frame_count % 3 == 0:
            # Low res for detection
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            face_locations = face_recognition.face_locations(rgb_small, model="hog")
            # Scale back up
            state.latest_face_locations = [(t*4, r*4, b*4, l*4) for (t, r, b, l) in face_locations]
            
            if state.latest_face_locations:
                # Prediction
                rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                preds = core.predict_multi_vote(rgb_full, state.latest_face_locations)
                state.latest_predictions = preds
                
                # Update counters
                for name, dist in preds:
                    if name != "Unknown" and name not in state._seen_ids:
                        state.identifications_today += 1
                        state._seen_ids.add(name)
            else:
                state.latest_predictions = []

        with state._lock:
            state.latest_frame = frame

# Start the worker thread
threading.Thread(target=camera_worker, daemon=True).start()

# --- API Endpoints ---

@app.get("/")
async def get_index():
    with open("ui/index.html", "r") as f:
        return HTMLResponse(f.read())

@app.get("/status")
async def get_status():
    return {
        "fps": state.current_fps,
        "identifications": state.identifications_today,
        "new_enrolled": state.new_enrolled,
        "alerts": state.active_alerts,
        "is_online": True
    }

@app.get("/people")
async def get_people():
    """Returns the list of enrolled people with their metadata."""
    people = []
    for lid, name in core.label_map.items():
        people.append({
            "id": lid,
            "name": name,
            "access_level": "LEVEL_2 // STAFF", # Default
            "confidence": "98.5%", # Mock
            "last_seen": "08:42 AM" # Mock
        })
    return people

@app.post("/enroll")
async def start_enroll(request: Request):
    data = await request.json()
    name = data.get("name")
    if not name:
        return JSONResponse({"status": "error", "message": "Name is required"}, status_code=400)
    
    # In a real app, this would trigger a state change for the camera worker
    # and start collecting frames. For now, we'll just mock the start.
    state.new_enrolled += 1
    return {"status": "success", "message": f"Started enrollment for {name}"}

# Video Feed (MJPEG)
def gen_frames():
    while True:
        with state._lock:
            if state.latest_frame is None:
                continue
            
            frame = state.latest_frame.copy()
            
            # Draw HUD elements (Mock for now, should match Aegis aesthetic)
            # In a real high-end UI, the HUD is handled in the browser via Canvas/WebGL
            # using metadata sent via WebSockets. But for simplicity, we can burn some info.
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
