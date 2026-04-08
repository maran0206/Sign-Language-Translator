# ISL Translator

Real-time Indian Sign Language (ISL) translator that uses computer vision and deep learning to capture hand/body landmarks from a webcam, recognize sign language gestures, and output translated text with optional text-to-speech.

## How It Works

```
Webcam (30 FPS)
    │
    ▼
MediaPipe Tasks API ──► 543 landmarks per frame
(HandLandmarker,         (42 hand + 33 pose + 468 face)
 PoseLandmarker,
 FaceLandmarker)
    │
    ▼
Sliding Window Buffer ──► 30 frames = 1 second
    │
    ▼
Conv1D + BiLSTM Model ──► Sign classification
    │
    ▼
Web Dashboard + TTS ──► Text output + spoken audio
```

1. OpenCV captures webcam frames at 30 FPS
2. MediaPipe Tasks API extracts 543 landmarks (42 hand, 33 pose, 468 face) from each frame
3. A sliding window buffer collects 30 consecutive frames (1 second of video)
4. The landmark sequence is flattened to shape (30, 1629) and fed to a Conv1D + Bidirectional LSTM neural network
5. The model classifies the sequence as one of the trained signs
6. The result is displayed on a web dashboard via WebSocket and optionally spoken aloud via pyttsx3 TTS

## Architecture

The system is built around five core interfaces defined in `src/interfaces.py`:

- `VideoCaptureInterface` — camera initialization, frame capture, resource cleanup
- `LandmarkExtractorInterface` — landmark extraction, coordinate normalization, quality validation
- `SequenceModelInterface` — frame buffering, sequence prediction, confidence scoring
- `OutputInterface` — text formatting, TTS generation, display updates
- `WebInterfaceInterface` — video rendering, translation display, user input handling

Each interface has a concrete implementation that can be swapped independently.

## Project Structure

```
├── run.py                                 # Entry point — wires dependencies, starts server
├── src/
│   ├── interfaces.py                      # Abstract base classes
│   ├── models/
│   │   └── data_models.py                 # Point3D, LandmarkFrame, SignSequence, TranslationResult
│   ├── services/
│   │   └── sequence_model.py              # Conv1D + BiLSTM model (TensorFlow/Keras)
│   ├── video_processing/
│   │   ├── video_capture.py               # OpenCV webcam capture
│   │   └── landmark_extractor.py          # MediaPipe Tasks API landmark extraction
│   ├── output/
│   │   ├── translation_output.py          # Text formatting, history, TTS via OutputInterface
│   │   ├── tts_engine.py                  # pyttsx3 text-to-speech engine
│   │   └── dual_output_coordinator.py     # Coordinates text + speech output together
│   ├── utils/
│   │   ├── error_handler.py               # Categorized errors, logging, callbacks
│   │   ├── offline_processor.py           # Network monitoring, operation queuing
│   │   └── person_selector.py             # Multi-person detection, primary signer selection
│   ├── training/
│   │   ├── collect_data.py                # Webcam data collection tool (MediaPipe Tasks API)
│   │   ├── generate_synthetic_data.py     # Synthetic training data generator
│   │   ├── data_preprocessing.py          # Dataset loading, normalization, vocabulary building
│   │   ├── train_model.py                 # Real Keras model.fit() training pipeline
│   │   └── evaluate_model.py              # Accuracy, latency, confusion matrix evaluation
│   └── web/
│       ├── api_server.py                  # FastAPI + WebSocket server
│       ├── web_interface.py               # Dashboard state management
│       └── static/                        # Frontend (HTML/CSS/JS)
├── models/
│   ├── mediapipe/                         # MediaPipe .task model files (hand, pose, face)
│   ├── isl_model.weights.h5              # Trained Keras model weights
│   ├── isl_model_vocab.json              # Sign label → class index mapping
│   ├── isl_model_history.json            # Training loss/accuracy history
│   └── isl_model_report.json             # Training report
├── data/
│   ├── synthetic/                         # Generated synthetic landmark data
│   ├── real/                              # Webcam-collected real landmark data
│   └── combined/                          # Merged dataset for training
├── requirements.txt
└── setup.py
```

## Prerequisites

- Python 3.9+ (tested on 3.13)
- Webcam
- pip
- TensorFlow 2.10+ (for real model training and inference)

## Installation

```bash
# Clone the repo
git clone <repo-url>
cd isl-translator

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Install websocket support for uvicorn (required on Windows)
pip install "uvicorn[standard]"

# Install the package in dev mode
pip install -e .
```

### MediaPipe Model Files

The landmark extractor requires MediaPipe `.task` model files. They are downloaded to `models/mediapipe/` during setup. If missing, download them manually:

```bash
mkdir -p models/mediapipe
# Hand landmarker
curl -o models/mediapipe/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
# Pose landmarker
curl -o models/mediapipe/pose_landmarker.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
# Face landmarker
curl -o models/mediapipe/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

## Quick Start

```bash
# 1. Start the web server
python run.py

# 2. Open in browser
#    http://127.0.0.1:8000

# 3. Click "Start" to begin translation session
# 4. Make sign language gestures in front of your webcam
# 5. Translations appear in real-time on the dashboard
```

## Training Pipeline

The model needs training data to recognize signs. There are three approaches:

### Option 1: Synthetic Data (for testing the pipeline)

```bash
# Generate 50 samples per sign for 48 signs (2400 total)
python -m src.training.generate_synthetic_data --output data/synthetic --samples 50

# Train
python -m src.training.train_model --dataset data/synthetic --output models/isl_model --vocab-size 48 --epochs 30
```

Synthetic data has artificial landmark patterns — useful for verifying the pipeline works, but won't produce accurate real-world predictions.

### Option 2: Real Webcam Data (recommended for accuracy)

```bash
# Interactive mode — prompts for sign label and sample count
python -m src.training.collect_data --interactive --output data/real

# Or collect a specific sign
python -m src.training.collect_data --sign HELLO --samples 30 --output data/real
```

During collection:
- Type a sign label (e.g. `THANK YOU`) and number of samples
- Press ENTER in the terminal to start recording each 30-frame sample
- Hold the sign steady during the ~1 second recording
- Type `done` when finished

Collect at least 20-30 samples per sign for reasonable accuracy.

### Option 3: Combined (real + synthetic)

Mix real data for key signs with synthetic data for others to bootstrap the model:

```bash
# Train on combined dataset
python -m src.training.train_model --dataset data/combined --output models/isl_model --vocab-size 9 --epochs 30
```

### After Training

Training produces these files in `models/`:
- `isl_model.weights.h5` — Keras model weights
- `isl_model_vocab.json` — sign label to class index mapping
- `isl_model_history.json` — training loss/accuracy per epoch
- `isl_model_report.json` — training configuration and final metrics

`run.py` loads the weights and vocabulary automatically on startup.

## Supported Signs

The default vocabulary includes 48 signs (configurable via `--vocab-size`):

| Category | Signs |
|---|---|
| Letters (A-Z) | A B C D E F G H I J K L M N O P Q R S T U V W X Y Z |
| Words | HELLO, GOODBYE, THANK_YOU, PLEASE, YES, NO, SORRY, HELP, WATER, FOOD, HOME, WORK, SCHOOL, FAMILY, FRIEND, LOVE, HAPPY, SAD, GOOD, BAD, BIG, SMALL, HOT, COLD, TODAY, TOMORROW, YESTERDAY, TIME, MONEY, BOOK, CAR, HOUSE, TREE, FLOWER, SUN, MOON, STAR |
| Numbers | 0 1 2 3 4 5 6 7 8 9 |

The actual signs recognized depend on what the model was trained on. The vocabulary file (`models/isl_model_vocab.json`) defines the active mapping.

## Web Dashboard

The dashboard at `http://127.0.0.1:8000` provides:

- Live webcam feed with landmark overlay
- Real-time translation text with confidence percentage
- Translation history (deduplicated — only logs when the sign changes)
- Text-to-speech (speaks new translations, doesn't repeat)
- Settings panel:
  - Font size (16-48px)
  - Confidence threshold (50-100%)
  - Audio on/off
  - High contrast mode
  - Landmark overlay on/off

Communication between browser and server uses WebSocket for low-latency frame streaming.

## Key Configuration

| Setting | Default | Where |
|---|---|---|
| Camera ID | `0` | `run.py` → `VideoCaptureModule(camera_id=0)` |
| Target FPS | `30` | `VideoCaptureModule` |
| Sequence length | 30 frames | `SequenceBuffer(max_frames=30)` |
| Confidence threshold | `0.7` | `SessionConfig` in `api_server.py` |
| Vocab size | matches training | `run.py` → `SequenceModel(vocab_size=...)` |
| Model weights | `models/isl_model.weights.h5` | `run.py` → `model_path=` |
| Vocabulary | `models/isl_model_vocab.json` | `run.py` → `vocab_path=` |
| Server host | `127.0.0.1` | `run.py` |
| Server port | `8000` | `run.py` |

## Offline Support

The `OfflineProcessor` monitors network connectivity and queues cloud-dependent operations (model updates, cloud TTS, analytics) for automatic retry when the connection is restored. Core translation (webcam → landmarks → model → text) works fully offline.

## Error Handling

Errors are categorized by type and severity:

| Error Class | Category | Example |
|---|---|---|
| `CameraAccessError` | CAMERA | Webcam not found or permission denied |
| `LandmarkExtractionError` | LANDMARK | MediaPipe model file missing |
| `ModelPredictionError` | MODEL | Invalid input shape, model not loaded |
| `AudioOutputError` | AUDIO | TTS engine initialization failure |
| `NetworkError` | NETWORK | Connection timeout for cloud operations |

The `ErrorHandler` provides logging, error history, statistics, and callback registration per category.

## Tech Stack

| Component | Technology |
|---|---|
| Landmark detection | MediaPipe Tasks API (0.10.33+) |
| Deep learning | TensorFlow/Keras (Conv1D + BiLSTM) |
| Web server | FastAPI + WebSocket |
| Video capture | OpenCV |
| Text-to-speech | pyttsx3 |
| Frontend | Vanilla HTML/CSS/JS |
