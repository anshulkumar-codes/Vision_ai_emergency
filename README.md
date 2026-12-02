# Vision AI Emergency Vehicle Green-Wave Priority & Traffic Engine

An offline, real-time computer vision and adaptive traffic signal control system that detects emergency vehicles (`ambulance`, `fire_truck`) and general traffic (`car`, `bus`, `truck`), computes Shapely ROI polygon lane density, triggers deterministic **Green-Wave Signal Preemption**, and generates structured municipal incident audit logs via a local **Ollama SLM** (with automatic deterministic fallback).

---

## Key Capabilities

1. **YOLOv8 + ONNX INT8 Vehicle Detection (`app/vision/`)**
   - 5-class detector (`car`, `bus`, `truck`, `ambulance`, `fire_truck`) with shared preprocessing, NMS, and annotation utilities (`BaseVehicleDetector`, `VehicleDetector`, `ONNXVehicleDetector`).
   - Static INT8 quantization script (`scripts/export_onnx_int8.py`) preserving detection head decode accuracy while accelerating CPU/edge inference.
2. **Shapely ROI Lane Density Engine (`app/density/`)**
   - Evaluates polygon intersection area (`intersection_area / roi_area`) for multiple configurable intersection approaches (`configs/roi_zones.yaml`), producing `density_score`, `density_percentage`, `CongestionLevel` (`LOW`, `MEDIUM`, `HIGH`), per-class counts, and emergency presence flags.
3. **Deterministic Green-Wave Signal Controller (`app/controller/`)**
   - Safety-first state machine (`BASE_GREEN`, `DENSITY_EXTENSION`, `YELLOW_TRANSITION`, `ALL_RED_CLEARANCE`, `GREEN_WAVE_OVERRIDE`).
   - Enforces yellow + all-red clearance before switching opposing phases, holds emergency green for configurable minimum & clear-grace windows (`configs/app_config.yaml`), restores the preempted phase, enforces per-lane cooldown, and emits `EmergencyEventRecord` telemetry.
4. **Local Ollama SLM Telemetry Logger (`app/slm/`)**
   - Consumes `EmergencyEventRecord.to_slm_payload()` using a local Ollama model (default `qwen2.5:3b` via `http://localhost:11434`).
   - Validates structured JSON outputs (`summary`, `severity`, `recommended_action`, `compliance_notes`) via Pydantic and automatically falls back to a deterministic offline template if Ollama is unreachable or returns malformed output, persisting JSONL records to `logs/incident_audit_logs.jsonl`.
5. **FastAPI REST Backend (`app/api/`)**
   - Endpoints:
     - `GET /api/v1/health` — Detector, ROI zones, uptime, and Ollama health probe.
     - `POST /api/v1/process-frame` — Frame inference, ROI density, signal state step, optional annotated JPEG (`base64`), and automatic audit log generation on emergency clearance.
     - `GET /api/v1/signal-status` — Real-time signal lamp states, timers, lane densities, and recent audit logs (supports `?tick=true`).
     - `POST /api/v1/generate-log` — Generate a validated incident audit log on demand.
     - `GET /api/v1/logs` — Retrieve persisted audit logs (newest first).
6. **Streamlit Operations Command Center (`app/dashboard/`)**
   - Supports both **Embedded Standalone Pipeline** mode (single-command launch) and **FastAPI Backend (HTTP)** mode.
   - Live/uploaded traffic video playback, test-image sequence streaming, single-image upload, and webcam snapshot capture.
   - Annotated ROI polygon + bounding-box visualization, real-time Green-Wave Override alert banner, per-lane signal lamp cards, Plotly density gauges & trend charts, inference latency / FPS metrics, and AI Incident Audit Log viewer with JSONL export.

---

## Project Structure

```text
visionAiEmergency/
├── app/
│   ├── api/                 # FastAPI app, runtime wiring, Pydantic schemas
│   ├── controller/          # Deterministic Green-Wave signal state machine
│   ├── core/                # Centralized paths, constants, YAML config loader
│   ├── dashboard/           # Streamlit + Plotly Command Center & backend clients
│   ├── density/             # Shapely ROI polygon density engine & overlay renderer
│   ├── slm/                 # Local Ollama SLM telemetry logger & fallback engine
│   └── vision/              # PyTorch & ONNX Runtime YOLO vehicle detectors
├── configs/
│   ├── app_config.yaml      # Vision, signal timing, backend, and Ollama settings
│   ├── dataset.yaml         # Ultralytics 5-class dataset definition
│   └── roi_zones.yaml       # Normalized lane ROI polygons & congestion thresholds
├── scripts/
│   ├── prepare_dataset.py   # Remap, validate, and split raw datasets
│   ├── train.py             # Train YOLOv8/YOLO11 weights
│   ├── export_onnx_int8.py  # Export FP32 ONNX and calibrate static INT8 ONNX
│   └── benchmark_vision.py  # Latency, FPS, and INT8 parity benchmarking
├── tests/                   # Unit and end-to-end pytest suite
├── models/                  # Local trained weights (gitignored)
├── data/                    # Local raw & processed datasets (gitignored)
└── requirements.txt
```

---

## Setup & Installation

Python **3.11** is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# Optional: Install CUDA-enabled PyTorch first if using an NVIDIA GPU
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

### Optional: Local Ollama SLM Setup
If you want live LLM-authored summaries instead of the deterministic offline template fallback:

```bash
ollama pull qwen2.5:3b
ollama serve
```

---

## Running the Application

### Option 1: Standalone Streamlit Command Center (Single Process)
```bash
streamlit run app/dashboard/streamlit_app.py
```
Select **Embedded Standalone Pipeline** in the sidebar to run detection, ROI density, signal preemption, and audit logging directly in-process.

### Option 2: FastAPI Backend + Streamlit Frontend (Two Processes)
1. Start the FastAPI server:
   ```bash
   uvicorn app.api.main:app --host 127.0.0.1 --port 8000
   ```
   Interactive API docs are available at `http://127.0.0.1:8000/docs`.
2. Start the Streamlit dashboard and choose **FastAPI Backend (HTTP)** in the sidebar:
   ```bash
   streamlit run app/dashboard/streamlit_app.py
   ```

---

## Training, Quantization & Benchmarking Scripts

```bash
# Prepare merged 5-class dataset under data/processed/
python scripts/prepare_dataset.py

# Train YOLOv8n detector
python scripts/train.py --model models/yolov8n.pt --epochs 50 --batch 16

# Export and calibrate INT8 ONNX model
python scripts/export_onnx_int8.py

# Benchmark PyTorch vs ONNX FP32 vs ONNX INT8
python scripts/benchmark_vision.py
```

---

## Running Tests

```bash
pytest -v
```
