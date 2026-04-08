# ISL Translator Design Document

## Overview

The ISL Translator is a real-time computer vision system that translates Indian Sign Language into text and speech. The system employs a keypoint-based approach using MediaPipe Holistic for efficient landmark extraction, followed by a sequence model for temporal gesture recognition. The architecture prioritizes performance on standard hardware while maintaining high accuracy for both static fingerspelling and dynamic gesture recognition.

## Architecture

The system follows a modular pipeline architecture with four main components:

1. **Video Capture & Preprocessing Layer**: Handles webcam input and frame preprocessing
2. **Landmark Extraction Layer**: Uses MediaPipe Holistic to extract 543 keypoints per frame
3. **Sequence Processing Layer**: Temporal modeling using Conv1D + Bi-LSTM or Transformer
4. **Output Layer**: Text display and TTS conversion with web interface

```mermaid
graph TD
    A[Webcam Feed] --> B[Frame Preprocessing]
    B --> C[MediaPipe Holistic]
    C --> D[Landmark Normalization]
    D --> E[Sequence Buffer 30 frames]
    E --> F[Conv1D + Bi-LSTM Model]
    F --> G[Classification Output]
    G --> H[Text Display]
    G --> I[TTS Engine]
    H --> J[Web Dashboard]
    I --> J
```

## Components and Interfaces

### Video Capture Module
- **Interface**: `VideoCaptureInterface`
- **Responsibilities**: 
  - Capture frames at 30+ FPS from webcam
  - Handle camera initialization and cleanup
  - Provide frame preprocessing (resize, color conversion)
- **Key Methods**: `initialize_camera()`, `capture_frame()`, `release_camera()`

### Landmark Extraction Module
- **Interface**: `LandmarkExtractorInterface`
- **Responsibilities**:
  - Extract 543 landmarks using MediaPipe Holistic
  - Normalize coordinates relative to body position
  - Handle missing or occluded landmarks
- **Key Methods**: `extract_landmarks(frame)`, `normalize_coordinates(landmarks)`, `validate_landmarks(landmarks)`

### Sequence Processing Module
- **Interface**: `SequenceModelInterface`
- **Responsibilities**:
  - Maintain sliding window of 30 frames
  - Process temporal sequences through neural network
  - Output probability distributions for ISL vocabulary
- **Key Methods**: `add_frame(landmarks)`, `predict_sequence()`, `get_confidence_scores()`

### Translation Output Module
- **Interface**: `OutputInterface`
- **Responsibilities**:
  - Convert model predictions to readable text
  - Generate speech audio using TTS
  - Manage translation history and context
- **Key Methods**: `format_translation(prediction)`, `generate_speech(text)`, `update_display(text)`

### Web Dashboard Module
- **Interface**: `WebInterfaceInterface`
- **Responsibilities**:
  - Provide real-time video display with landmark overlay
  - Show translation results and confidence scores
  - Handle user controls and settings
- **Key Methods**: `render_video_feed()`, `display_translation()`, `handle_user_input()`

## Data Models

### LandmarkFrame
```python
class LandmarkFrame:
    timestamp: float
    hand_landmarks: List[Point3D]  # 21 points per hand (42 total)
    pose_landmarks: List[Point3D]  # 33 points
    face_landmarks: List[Point3D]  # 468 points
    confidence_scores: Dict[str, float]
    is_valid: bool
```

### Point3D
```python
class Point3D:
    x: float  # Normalized coordinate [0, 1]
    y: float  # Normalized coordinate [0, 1]
    z: float  # Depth relative to wrist
    visibility: float  # Confidence score [0, 1]
```

### SignSequence
```python
class SignSequence:
    frames: List[LandmarkFrame]  # 30 frames
    duration: float  # 1.0 second
    sequence_id: str
    start_timestamp: float
    end_timestamp: float
```

### TranslationResult
```python
class TranslationResult:
    predicted_text: str
    confidence_score: float
    sign_type: SignType  # STATIC or DYNAMIC
    processing_time: float
    alternative_predictions: List[Tuple[str, float]]
```

### SignType
```python
class SignType(Enum):
    STATIC = "fingerspelling"  # Individual letters
    DYNAMIC = "gesture"        # Complete words/phrases
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property 1: Frame processing performance
*For any* valid video frame, extracting landmarks should complete within 33ms to maintain real-time performance at 30+ FPS.
**Validates: Requirements 1.1**

### Property 2: Normalization preserves relative positions
*For any* set of extracted landmarks, normalizing them at different scales or camera distances should preserve the relative spatial relationships between keypoints.
**Validates: Requirements 1.2**

### Property 3: Sequence processing produces output
*For any* valid 30-frame sign sequence, the sequence model should produce a translation output with a confidence score.
**Validates: Requirements 1.3**

### Property 4: Dual output generation
*For any* recognized sign, the system should generate both text display output and audio output simultaneously.
**Validates: Requirements 1.4**

### Property 5: Sign type classification
*For any* sign sequence, the classifier should correctly identify whether it is a static fingerspelling sign or a dynamic gesture sign based on temporal motion patterns.
**Validates: Requirements 1.5**

### Property 6: Translation concatenation order
*For any* sequence of multiple recognized signs, the concatenated output should preserve the temporal order of the individual translations.
**Validates: Requirements 2.3**

### Property 7: Landmark count invariant
*For any* valid video frame processed through MediaPipe Holistic, the landmark extractor should return exactly 543 keypoints (21 per hand × 2 + 33 pose + 468 face).
**Validates: Requirements 3.1**

### Property 8: Memory stability over time
*For any* extended sequence of frame processing operations, memory usage should remain bounded and not grow linearly with the number of processed frames.
**Validates: Requirements 3.4**

### Property 9: Concurrent session independence
*For any* two concurrent translation sessions, processing frames in one session should not affect the translation results of the other session.
**Validates: Requirements 3.5**

### Property 10: Sequence length invariant
*For any* sign sequence buffer, it should contain exactly 30 consecutive frames before being passed to the sequence model.
**Validates: Requirements 4.1**

### Property 11: Valid probability distribution
*For any* sequence processed by the model, the output probability distribution should sum to 1.0 (within floating-point tolerance) and all individual probabilities should be between 0 and 1.
**Validates: Requirements 4.3**

### Property 12: Variable length handling
*For any* sign sequence regardless of its natural duration, the system should produce a valid translation output through appropriate padding or truncation.
**Validates: Requirements 4.5**

### Property 13: Translation text display
*For any* recognized sign with confidence above threshold, the web interface should display the translated text with minimum font size of 24px.
**Validates: Requirements 5.3**

### Property 14: Accessibility attributes
*For any* interactive UI element in the web dashboard, it should have proper ARIA labels and keyboard event handlers for accessibility compliance.
**Validates: Requirements 5.5**

### Property 15: Low confidence feedback
*For any* landmark detection with confidence score below 0.6, the system should provide user feedback indicating poor detection quality.
**Validates: Requirements 6.1**

### Property 16: Multiple person handling
*For any* frame containing more than one person's landmarks, the system should either select the primary signer based on proximity/centrality or request user clarification.
**Validates: Requirements 6.2**

### Property 17: Offline processing continuity
*For any* processing operation, the system should continue functioning when network connectivity is unavailable, with only cloud-dependent features being queued.
**Validates: Requirements 6.3**

### Property 18: Uncertainty indication
*For any* prediction with confidence score below 0.7, the system should indicate uncertainty in the output rather than presenting it as a definitive translation.
**Validates: Requirements 6.4**

### Property 19: Error logging and messaging
*For any* system error or exception, the system should both log detailed technical information and display a user-friendly error message.
**Validates: Requirements 6.5**

## Error Handling

### Landmark Extraction Errors
- **Missing Landmarks**: When MediaPipe cannot detect hands or face, the system should skip the frame and continue processing, displaying a "Detection Lost" indicator after 3 consecutive failures.
- **Low Confidence Detection**: Landmarks with visibility scores below 0.5 should be flagged, and if more than 30% of landmarks are low-confidence, the frame should be rejected.
- **Occlusion Handling**: Partial occlusions should be handled gracefully by interpolating missing landmarks from previous frames (up to 5 frames back).

### Model Prediction Errors
- **Low Confidence Predictions**: Predictions with confidence below 0.7 should be marked with an uncertainty indicator (e.g., "Possibly: [word]").
- **Ambiguous Gestures**: When top-2 predictions have confidence scores within 0.15 of each other, display both alternatives.
- **Out-of-Vocabulary Signs**: Unknown gestures should trigger a "Sign not recognized" message rather than forcing a prediction.

### System Errors
- **Camera Access Failure**: Display clear error message with troubleshooting steps (check permissions, ensure camera not in use).
- **Model Loading Failure**: Provide fallback to simpler model or offline mode with reduced vocabulary.
- **TTS Engine Failure**: Continue displaying text translations even if audio generation fails.
- **Memory Overflow**: Implement frame buffer limits and automatic cleanup of old sequences.

### Network Errors
- **Connection Loss**: Queue any cloud-dependent operations (e.g., model updates, usage analytics) and continue local processing.
- **Timeout Errors**: Implement 5-second timeout for network operations with automatic retry (max 3 attempts).

## Testing Strategy

### Unit Testing
The system will use pytest for unit testing with the following focus areas:

- **Landmark Normalization**: Test coordinate transformation functions with known input/output pairs
- **Sequence Buffer Management**: Test frame addition, removal, and sliding window behavior
- **Probability Distribution Validation**: Test that model outputs are valid probability distributions
- **Text Concatenation**: Test translation merging logic with various input sequences
- **Error Handler Functions**: Test each error handling path with simulated failures

### Property-Based Testing
The system will use Hypothesis (Python) for property-based testing to verify universal properties across many randomly generated inputs:

- **Configuration**: Each property test will run a minimum of 100 iterations to ensure thorough coverage
- **Test Tagging**: Each property-based test will include a comment explicitly referencing the correctness property from this design document
- **Tag Format**: `# Feature: isl-translator, Property {number}: {property_text}`
- **Single Property Per Test**: Each correctness property will be implemented by exactly one property-based test

**Property Test Coverage**:
- Frame processing performance across random frame sizes and content
- Normalization invariance across different scales and positions
- Sequence processing with randomly generated landmark sequences
- Concurrent session independence with parallel execution
- Probability distribution validity across all model outputs
- Variable-length sequence handling with different durations
- Error handling behavior with simulated failure conditions

### Integration Testing
- **End-to-End Pipeline**: Test complete flow from camera input to text/audio output
- **MediaPipe Integration**: Verify landmark extraction with real video samples
- **TTS Integration**: Test text-to-speech conversion with various text inputs
- **Web Interface**: Test user interactions and real-time display updates

### Performance Testing
- **Frame Rate Benchmarking**: Measure sustained FPS under various conditions
- **Latency Measurement**: Track end-to-end latency from gesture to translation
- **Memory Profiling**: Monitor memory usage over extended sessions
- **Concurrent Load**: Test system behavior with multiple simultaneous users

## Implementation Notes

### Technology Stack
- **Backend**: Python 3.9+
- **Computer Vision**: OpenCV 4.5+, MediaPipe 0.10+
- **Deep Learning**: TensorFlow 2.x or PyTorch 1.13+
- **Web Framework**: Flask or FastAPI for backend, React or Streamlit for frontend
- **TTS Engine**: pyttsx3 or Google Cloud TTS
- **Testing**: pytest, Hypothesis

### Model Architecture Details
- **Input Shape**: (30, 543, 3) - 30 frames, 543 landmarks, 3 coordinates (x, y, z)
- **Conv1D Layer**: 64 filters, kernel size 3, ReLU activation
- **Bi-LSTM Layer**: 128 units, dropout 0.3
- **Dense Layers**: 64 units (ReLU) → num_classes (Softmax)
- **Output**: Probability distribution over ISL vocabulary (initially 50-100 common signs)

### Deployment Considerations
- **Model Size**: Keep model under 50MB for fast loading
- **Browser Compatibility**: Ensure WebRTC support for camera access
- **Mobile Responsiveness**: Design UI to work on tablets and smartphones
- **Offline Capability**: Package core model for offline use
