# Civic Sentinel — Pothole Detection

A deep learning–powered pothole detection system featuring a FastAPI inference backend, a responsive web frontend (**Civic Sentinel**), and a real-time mobile IP camera detector using OpenCV.

## Features

- **Web Interface (`frontend/index.html`)**: Drag-and-drop or click-to-upload road image UI built with Tailwind CSS, displaying classification (`Pothole` / `Normal Road`) and prediction confidence.
- **FastAPI Backend (`main.py`)**: REST API with a `POST /predict` endpoint that preprocesses uploaded images (`224x224`, normalized) and runs TensorFlow `SavedModel` inference.
- **Live Mobile Camera Detection (`mobile_camera_pothole_detector.py`)**: Real-time video stream inference via OpenCV (`cv2.VideoCapture`) for IP webcam feeds, overlaying detection labels and confidence scores on each frame.

## Project Structure

```text
.
├── frontend/
│   └── index.html                     # Civic Sentinel web UI
├── main.py                            # FastAPI inference server
├── mobile_camera_pothole_detector.py  # Real-time IP camera detection script
├── .gitignore                         # Ignores venv, caches, and model weights
└── README.md
```

> **Note:** Trained model files (`model/` and `pothole_saved_model/`) and the local virtual environment (`venv/`) are excluded from this repository via `.gitignore`.

## Prerequisites

- Python 3.9+
- A trained TensorFlow SavedModel placed in `pothole_saved_model/` in the project root (expected signature: `serving_default`, input size `224x224x3` RGB normalized to `[0, 1]`, binary sigmoid output where `> 0.5` indicates `Pothole`).

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/sahilc497/Pothole-Detection.git
   cd Pothole-Detection
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1
   # Linux / macOS
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install fastapi uvicorn python-multipart tensorflow numpy pillow opencv-python
   ```

4. **Add your trained model**
   Place your exported TensorFlow SavedModel directory at:
   ```text
   pothole_saved_model/
   ```

## Usage

### 1. Start the FastAPI Backend

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

- Health check: `GET http://127.0.0.1:8000/`
- Prediction endpoint: `POST http://127.0.0.1:8000/predict` (multipart form-data with field `file`)

### 2. Launch the Web Frontend

Open `frontend/index.html` directly in your browser (or serve it with a local static server) while the FastAPI server is running on `http://127.0.0.1:8000`.

### 3. Run Live Mobile Camera Detection

1. Install an IP camera streaming app on your phone (e.g., IP Webcam) and connect your phone and PC to the same network.
2. Update `stream_url` in `mobile_camera_pothole_detector.py` with your phone's stream URL (e.g., `http://<phone-ip>:8080/video`).
3. Run the detector:
   ```bash
   python mobile_camera_pothole_detector.py
   ```
4. Press `ESC` to exit the live preview window.
