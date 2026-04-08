"""Sequence processing model for ISL translation"""

import numpy as np
import time
from typing import List, Dict, Optional, Tuple
import logging

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_AVAILABLE = True
except ImportError:
    # Mock TensorFlow for testing when not available
    TENSORFLOW_AVAILABLE = False
    
    class MockModel:
        def __init__(self):
            self.input_shape = (None, 30, 1629)
            self.output_shape = (None, 50)
            self.optimizer = "adam"
            self.loss = "sparse_categorical_crossentropy"
        
        def predict(self, x, verbose=0):
            batch_size = x.shape[0]
            vocab_size = self.output_shape[1]
            # Return random probability distribution
            probs = np.random.random((batch_size, vocab_size))
            # Normalize to sum to 1
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            return probs
        
        def compile(self, optimizer, loss, metrics):
            self.optimizer = optimizer
            self.loss = loss
            self.metrics = metrics
        
        def count_params(self):
            return 1000000
        
        def save_weights(self, path):
            pass
        
        def load_weights(self, path):
            pass
        
        def summary(self):
            print("Mock Model Summary")
            print("Total params: 1,000,000")
    
    class MockKeras:
        class Sequential:
            def __init__(self, layers=None):
                self.model = MockModel()
                return self.model
        
        class optimizers:
            class Adam:
                def __init__(self, learning_rate=0.001):
                    self.learning_rate = learning_rate
        
        class layers:
            class Input:
                def __init__(self, shape, name=None):
                    pass
            
            class Conv1D:
                def __init__(self, filters, kernel_size, activation=None, padding=None, name=None):
                    pass
            
            class Dropout:
                def __init__(self, rate, name=None):
                    pass
            
            class Bidirectional:
                def __init__(self, layer, name=None):
                    pass
            
            class LSTM:
                def __init__(self, units, return_sequences=False, dropout=0, recurrent_dropout=0):
                    pass
            
            class Dense:
                def __init__(self, units, activation=None, name=None):
                    pass
    
    if not TENSORFLOW_AVAILABLE:
        keras = MockKeras()

from src.interfaces import SequenceModelInterface
from src.models.data_models import LandmarkFrame, SignSequence, TranslationResult, SignType, SequenceBuffer


class SequenceModel(SequenceModelInterface):
    """Neural network model for processing sign language sequences"""
    
    def __init__(self, vocab_size: int = 100, model_path: Optional[str] = None, vocab_path: Optional[str] = None):
        """Initialize sequence model
        
        Args:
            vocab_size: Size of ISL vocabulary (default 100 for common signs)
            model_path: Path to pre-trained model (optional)
            vocab_path: Path to vocabulary JSON file (optional)
        """
        self.vocab_size = vocab_size
        self.model_path = model_path
        self.model = None
        self.sequence_buffer = SequenceBuffer(max_frames=30)
        self.is_trained = False
        
        # Load vocabulary from file if provided, otherwise use default
        if vocab_path:
            self.vocab_mapping = self._load_vocab(vocab_path)
            self.vocab_size = len(self.vocab_mapping)
        else:
            self.vocab_mapping = self._create_vocab_mapping()
        self.reverse_vocab = {v: k for k, v in self.vocab_mapping.items()}
        
        # Build and compile model
        self._build_model()
        self._compile_model()
        
        # Load pre-trained weights if available
        if model_path:
            self._load_model(model_path)
    
    def _load_vocab(self, vocab_path: str) -> Dict[str, int]:
        """Load vocabulary mapping from JSON file"""
        import json
        try:
            with open(vocab_path, 'r') as f:
                vocab = json.load(f)
            logging.info(f"Loaded vocabulary with {len(vocab)} signs from {vocab_path}")
            return vocab
        except Exception as e:
            logging.warning(f"Failed to load vocabulary from {vocab_path}: {e}")
            return self._create_vocab_mapping()
    
    def _create_vocab_mapping(self) -> Dict[str, int]:
        """Create vocabulary mapping for ISL signs
        
        Returns:
            Dict[str, int]: Mapping from sign text to class index
        """
        # Common ISL signs and fingerspelling (simplified set)
        common_signs = [
            # Fingerspelling (A-Z)
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            # Common words
            'HELLO', 'GOODBYE', 'THANK_YOU', 'PLEASE', 'YES', 'NO', 'SORRY',
            'HELP', 'WATER', 'FOOD', 'HOME', 'WORK', 'SCHOOL', 'FAMILY',
            'FRIEND', 'LOVE', 'HAPPY', 'SAD', 'GOOD', 'BAD', 'BIG', 'SMALL',
            'HOT', 'COLD', 'TODAY', 'TOMORROW', 'YESTERDAY', 'TIME', 'MONEY',
            'BOOK', 'CAR', 'HOUSE', 'TREE', 'FLOWER', 'SUN', 'MOON', 'STAR',
            # Numbers 0-9
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            # Special tokens
            'UNKNOWN', 'SPACE', 'DELETE'
        ]
        
        # Ensure we don't exceed vocab_size
        signs_to_use = common_signs[:self.vocab_size]
        return {sign: idx for idx, sign in enumerate(signs_to_use)}
    
    def _build_model(self) -> None:
        """Build Conv1D + Bi-LSTM neural network architecture"""
        # Input shape: (batch_size, 30, 543, 3) -> (batch_size, 30, 1629)
        # Flatten the 543 landmarks * 3 coordinates = 1629 features per frame
        input_shape = (30, 1629)  # 30 frames, 1629 features per frame
        
        if TENSORFLOW_AVAILABLE:
            model = keras.Sequential([
                # Input layer
                layers.Input(shape=input_shape, name='landmark_input'),
                
                # Conv1D layer for temporal feature extraction
                layers.Conv1D(
                    filters=64,
                    kernel_size=3,
                    activation='relu',
                    padding='same',
                    name='conv1d_temporal'
                ),
                layers.Dropout(0.2, name='dropout_conv'),
                
                # Bidirectional LSTM for sequence modeling
                layers.Bidirectional(
                    layers.LSTM(
                        128,
                        return_sequences=True,
                        dropout=0.3,
                        recurrent_dropout=0.3
                    ),
                    name='bi_lstm_1'
                ),
                
                # Second Bidirectional LSTM layer
                layers.Bidirectional(
                    layers.LSTM(
                        64,
                        return_sequences=False,
                        dropout=0.3,
                        recurrent_dropout=0.3
                    ),
                    name='bi_lstm_2'
                ),
                
                # Dense layers for classification
                layers.Dense(128, activation='relu', name='dense_1'),
                layers.Dropout(0.4, name='dropout_dense'),
                layers.Dense(64, activation='relu', name='dense_2'),
                
                # Output layer with softmax for probability distribution
                layers.Dense(self.vocab_size, activation='softmax', name='output')
            ])
        else:
            # Use mock model for testing
            model = MockModel()
            model.output_shape = (None, self.vocab_size)
        
        self.model = model
        
        # Log model summary
        logging.info(f"Built sequence model with {self.model.count_params()} parameters")
    
    def _compile_model(self) -> None:
        """Compile model with appropriate loss function and optimizer"""
        if self.model is None:
            raise ValueError("Model must be built before compilation")
        
        if TENSORFLOW_AVAILABLE:
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
        else:
            # Mock compilation for testing
            self.model.compile(
                optimizer="adam",
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
        
        logging.info("Model compiled successfully")
    
    def _load_model(self, model_path: str) -> None:
        """Load pre-trained model weights
        
        Args:
            model_path: Path to saved model weights
        """
        try:
            self.model.load_weights(model_path)
            self.is_trained = True
            logging.info(f"Loaded model weights from {model_path}")
        except Exception as e:
            logging.warning(f"Could not load model weights: {e}")
            logging.info("Using randomly initialized weights")
    
    def _preprocess_sequence(self, sequence: SignSequence, handle_variable_length: bool = True) -> np.ndarray:
        """Preprocess sequence for model input with variable-length handling
        
        Args:
            sequence: Sign sequence to preprocess
            handle_variable_length: If True, handle sequences with != 30 frames
            
        Returns:
            np.ndarray: Preprocessed sequence ready for model input
        """
        frames = sequence.frames
        
        # Handle variable-length sequences
        if handle_variable_length:
            frames = self._handle_variable_length(frames)
        elif len(frames) != 30:
            raise ValueError(f"Sequence must have exactly 30 frames, got {len(frames)}")
        
        # Convert frames to numpy array
        # Shape: (30, 543, 3) -> (30, 1629)
        processed_frames = []
        
        for frame in frames:
            # Combine all landmarks into single array
            all_landmarks = []
            
            # Add hand landmarks (42 points * 3 coords = 126 features)
            for point in frame.hand_landmarks:
                all_landmarks.extend([point.x, point.y, point.z])
            
            # Add pose landmarks (33 points * 3 coords = 99 features)  
            for point in frame.pose_landmarks:
                all_landmarks.extend([point.x, point.y, point.z])
            
            # Add face landmarks (468 points * 3 coords = 1404 features)
            for point in frame.face_landmarks:
                all_landmarks.extend([point.x, point.y, point.z])
            
            # Ensure we have exactly 1629 features (543 * 3)
            if len(all_landmarks) != 1629:
                # Pad with zeros if missing landmarks
                while len(all_landmarks) < 1629:
                    all_landmarks.append(0.0)
                # Truncate if too many
                all_landmarks = all_landmarks[:1629]
            
            processed_frames.append(all_landmarks)
        
        # Convert to numpy array and add batch dimension
        sequence_array = np.array(processed_frames, dtype=np.float32)
        return np.expand_dims(sequence_array, axis=0)  # Shape: (1, 30, 1629)
    
    def _handle_variable_length(self, frames: List[LandmarkFrame]) -> List[LandmarkFrame]:
        """Handle variable-length sequences through padding or truncation
        
        Args:
            frames: List of landmark frames (may be < or > 30)
            
        Returns:
            List[LandmarkFrame]: Adjusted frame list with exactly 30 frames
        """
        target_length = 30
        current_length = len(frames)
        
        if current_length == target_length:
            return frames
        
        elif current_length < target_length:
            # Pad sequence by repeating the last frame
            return self._pad_sequence(frames, target_length)
        
        else:
            # Truncate sequence to target length
            return self._truncate_sequence(frames, target_length)
    
    def _pad_sequence(self, frames: List[LandmarkFrame], target_length: int) -> List[LandmarkFrame]:
        """Pad sequence to target length by repeating last frame
        
        Args:
            frames: List of landmark frames (< target_length)
            target_length: Desired sequence length
            
        Returns:
            List[LandmarkFrame]: Padded frame list
        """
        if not frames:
            # Create empty frames if no frames provided
            from src.models.data_models import Point3D
            empty_point = Point3D(x=0.0, y=0.0, z=0.0, visibility=0.0)
            empty_frame = LandmarkFrame(
                timestamp=0.0,
                hand_landmarks=[empty_point] * 42,
                pose_landmarks=[empty_point] * 33,
                face_landmarks=[empty_point] * 468,
                is_valid=False
            )
            return [empty_frame] * target_length
        
        padded_frames = frames.copy()
        last_frame = frames[-1]
        
        # Repeat last frame to reach target length
        while len(padded_frames) < target_length:
            # Create a copy of the last frame with updated timestamp
            import copy
            padded_frame = copy.deepcopy(last_frame)
            padded_frame.timestamp = last_frame.timestamp + (len(padded_frames) - len(frames) + 1) * 0.033
            padded_frames.append(padded_frame)
        
        return padded_frames
    
    def _truncate_sequence(self, frames: List[LandmarkFrame], target_length: int) -> List[LandmarkFrame]:
        """Truncate sequence to target length
        
        Args:
            frames: List of landmark frames (> target_length)
            target_length: Desired sequence length
            
        Returns:
            List[LandmarkFrame]: Truncated frame list
        """
        # Take the most recent frames (end of sequence)
        return frames[-target_length:]
    
    def validate_sequence(self, sequence: SignSequence) -> Tuple[bool, str]:
        """Validate sequence before processing
        
        Args:
            sequence: Sign sequence to validate
            
        Returns:
            Tuple[bool, str]: (is_valid, error_message)
        """
        if not sequence.frames:
            return False, "Sequence has no frames"
        
        # Check if frames have valid landmarks
        invalid_frames = 0
        for frame in sequence.frames:
            if not frame.is_valid:
                invalid_frames += 1
        
        # Allow up to 20% invalid frames
        invalid_ratio = invalid_frames / len(sequence.frames)
        if invalid_ratio > 0.2:
            return False, f"Too many invalid frames: {invalid_frames}/{len(sequence.frames)}"
        
        # Check landmark counts
        for i, frame in enumerate(sequence.frames):
            total_landmarks = frame.total_landmarks()
            if total_landmarks > 0 and total_landmarks != 543:
                return False, f"Frame {i} has incorrect landmark count: {total_landmarks}"
        
        return True, ""
    
    def preprocess_variable_sequence(self, sequence: SignSequence) -> Optional[np.ndarray]:
        """Preprocess sequence with variable length handling and validation
        
        Args:
            sequence: Sign sequence to preprocess (any length)
            
        Returns:
            Optional[np.ndarray]: Preprocessed sequence or None if invalid
        """
        # Validate sequence
        is_valid, error_msg = self.validate_sequence(sequence)
        if not is_valid:
            logging.warning(f"Invalid sequence: {error_msg}")
            return None
        
        try:
            # Preprocess with variable-length handling
            return self._preprocess_sequence(sequence, handle_variable_length=True)
        except Exception as e:
            logging.error(f"Error preprocessing sequence: {e}")
            return None
    
    def _classify_sign_type(self, sequence: SignSequence) -> SignType:
        """Classify whether sign is static or dynamic based on motion
        
        Args:
            sequence: Sign sequence to classify
            
        Returns:
            SignType: STATIC for fingerspelling, DYNAMIC for gestures
        """
        if not sequence.frames:
            return SignType.DYNAMIC
        
        # Calculate motion by comparing hand positions across frames
        motion_scores = []
        
        for i in range(1, len(sequence.frames)):
            prev_frame = sequence.frames[i-1]
            curr_frame = sequence.frames[i]
            
            # Calculate hand movement (first 42 landmarks are hands)
            if (len(prev_frame.hand_landmarks) >= 42 and 
                len(curr_frame.hand_landmarks) >= 42):
                
                total_movement = 0.0
                for j in range(min(42, len(prev_frame.hand_landmarks), len(curr_frame.hand_landmarks))):
                    prev_point = prev_frame.hand_landmarks[j]
                    curr_point = curr_frame.hand_landmarks[j]
                    
                    # Euclidean distance between points
                    movement = np.sqrt(
                        (curr_point.x - prev_point.x) ** 2 +
                        (curr_point.y - prev_point.y) ** 2 +
                        (curr_point.z - prev_point.z) ** 2
                    )
                    total_movement += movement
                
                motion_scores.append(total_movement)
        
        # Calculate average motion
        avg_motion = np.mean(motion_scores) if motion_scores else 0.0
        
        # Threshold for static vs dynamic classification
        # Static signs (fingerspelling) have less motion
        motion_threshold = 0.1
        
        return SignType.STATIC if avg_motion < motion_threshold else SignType.DYNAMIC
    
    def add_frame(self, landmarks: LandmarkFrame) -> None:
        """Add a landmark frame to the sequence buffer
        
        Args:
            landmarks: Landmark frame to add
        """
        self.sequence_buffer.add_frame(landmarks)
    
    def predict_sequence(self) -> Optional[TranslationResult]:
        """Process the current sequence and predict sign
        
        Returns:
            Optional[TranslationResult]: Prediction result if sequence is complete, None otherwise
        """
        if not self.sequence_buffer.is_complete():
            return None
        
        # Get complete sequence
        sequence = self.sequence_buffer.get_sequence()
        if sequence is None:
            return None
        
        return self.predict_from_sequence(sequence)
    
    def predict_from_sequence(self, sequence: SignSequence) -> Optional[TranslationResult]:
        """Predict sign from a given sequence (supports variable length)
        
        Args:
            sequence: Sign sequence to predict from
            
        Returns:
            Optional[TranslationResult]: Prediction result or None if error
        """
        start_time = time.time()
        
        try:
            # Preprocess sequence with variable-length handling
            input_data = self.preprocess_variable_sequence(sequence)
            if input_data is None:
                return None
            
            # Make prediction
            if self.model is None:
                raise ValueError("Model not initialized")
            
            predictions = self.model.predict(input_data, verbose=0)
            
            # Validate probability distribution
            if not self.validate_probability_distribution(predictions[0]):
                logging.warning("Invalid probability distribution from model")
                return None
            
            # Get top prediction and confidence
            predicted_class = np.argmax(predictions[0])
            confidence_score = float(predictions[0][predicted_class])
            
            # Get predicted text
            predicted_text = self.reverse_vocab.get(predicted_class, "UNKNOWN")
            
            # Classify sign type
            sign_type = self._classify_sign_type(sequence)
            
            # Get alternative predictions (top 3)
            top_indices = np.argsort(predictions[0])[-3:][::-1]
            alternatives = [
                (self.reverse_vocab.get(idx, "UNKNOWN"), float(predictions[0][idx]))
                for idx in top_indices[1:]  # Skip the top prediction
            ]
            
            processing_time = time.time() - start_time
            
            return TranslationResult(
                predicted_text=predicted_text,
                confidence_score=confidence_score,
                sign_type=sign_type,
                processing_time=processing_time,
                alternative_predictions=alternatives
            )
            
        except Exception as e:
            logging.error(f"Error during sequence prediction: {e}")
            return None
    
    def get_confidence_scores(self) -> Dict[str, float]:
        """Get confidence scores for current prediction
        
        Returns:
            Dict[str, float]: Mapping of predicted signs to confidence scores
        """
        if not self.sequence_buffer.is_complete():
            return {}
        
        sequence = self.sequence_buffer.get_sequence()
        if sequence is None:
            return {}
        
        try:
            input_data = self._preprocess_sequence(sequence)
            predictions = self.model.predict(input_data, verbose=0)
            
            # Return top 5 predictions with confidence scores
            top_indices = np.argsort(predictions[0])[-5:][::-1]
            confidence_scores = {}
            
            for idx in top_indices:
                sign_text = self.reverse_vocab.get(idx, "UNKNOWN")
                confidence = float(predictions[0][idx])
                confidence_scores[sign_text] = confidence
            
            return confidence_scores
            
        except Exception as e:
            logging.error(f"Error getting confidence scores: {e}")
            return {}
    
    def get_model_summary(self) -> str:
        """Get model architecture summary
        
        Returns:
            str: Model summary as string
        """
        if self.model is None:
            return "Model not initialized"
        
        import io
        import sys
        
        # Capture model summary
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        
        self.model.summary()
        
        sys.stdout = old_stdout
        return buffer.getvalue()
    
    def validate_probability_distribution(self, predictions: np.ndarray) -> bool:
        """Validate that predictions form a valid probability distribution
        
        Args:
            predictions: Model output predictions
            
        Returns:
            bool: True if valid probability distribution, False otherwise
        """
        if predictions is None or len(predictions) == 0:
            return False
        
        # Check if all probabilities are between 0 and 1
        if not np.all((predictions >= 0) & (predictions <= 1)):
            return False
        
        # Check if probabilities sum to approximately 1 (within tolerance)
        prob_sum = np.sum(predictions)
        tolerance = 1e-6
        return abs(prob_sum - 1.0) < tolerance
    
    def get_prediction_pipeline_status(self) -> Dict[str, any]:
        """Get status of the prediction pipeline
        
        Returns:
            Dict[str, any]: Pipeline status information
        """
        return {
            'model_initialized': self.model is not None,
            'model_trained': self.is_trained,
            'vocab_size': self.vocab_size,
            'buffer_frames': self.sequence_buffer.get_frame_count(),
            'buffer_complete': self.sequence_buffer.is_complete(),
            'memory_usage_bytes': self.sequence_buffer.get_memory_usage()
        }
    
    def process_batch_sequences(self, sequences: List[SignSequence]) -> List[TranslationResult]:
        """Process multiple sequences in batch for efficiency
        
        Args:
            sequences: List of sign sequences to process
            
        Returns:
            List[TranslationResult]: Batch prediction results
        """
        if not sequences:
            return []
        
        results = []
        start_time = time.time()
        
        try:
            # Preprocess all sequences
            batch_data = []
            for sequence in sequences:
                if sequence.is_complete():
                    input_data = self._preprocess_sequence(sequence)
                    batch_data.append(input_data[0])  # Remove batch dimension
            
            if not batch_data:
                return []
            
            # Convert to batch array
            batch_array = np.array(batch_data, dtype=np.float32)
            
            # Make batch prediction
            batch_predictions = self.model.predict(batch_array, verbose=0)
            
            # Process each prediction
            for i, (sequence, predictions) in enumerate(zip(sequences, batch_predictions)):
                if not sequence.is_complete():
                    continue
                
                # Get top prediction and confidence
                predicted_class = np.argmax(predictions)
                confidence_score = float(predictions[predicted_class])
                
                # Get predicted text
                predicted_text = self.reverse_vocab.get(predicted_class, "UNKNOWN")
                
                # Classify sign type
                sign_type = self._classify_sign_type(sequence)
                
                # Get alternative predictions
                top_indices = np.argsort(predictions)[-3:][::-1]
                alternatives = [
                    (self.reverse_vocab.get(idx, "UNKNOWN"), float(predictions[idx]))
                    for idx in top_indices[1:]
                ]
                
                result = TranslationResult(
                    predicted_text=predicted_text,
                    confidence_score=confidence_score,
                    sign_type=sign_type,
                    processing_time=(time.time() - start_time) / len(sequences),
                    alternative_predictions=alternatives
                )
                results.append(result)
            
            return results
            
        except Exception as e:
            logging.error(f"Error during batch prediction: {e}")
            return []
    
    def reset_sequence_buffer(self) -> None:
        """Reset the sequence buffer to start fresh"""
        self.sequence_buffer.clear()
    
    def get_buffer_status(self) -> Dict[str, any]:
        """Get current buffer status
        
        Returns:
            Dict[str, any]: Buffer status information
        """
        return {
            'frame_count': self.sequence_buffer.get_frame_count(),
            'is_complete': self.sequence_buffer.is_complete(),
            'max_frames': self.sequence_buffer.max_frames,
            'memory_usage': self.sequence_buffer.get_memory_usage()
        }
    
    def save_model(self, path: str) -> bool:
        """Save model weights to file
        
        Args:
            path: Path to save model weights
            
        Returns:
            bool: True if save successful, False otherwise
        """
        try:
            if self.model is None:
                return False
            
            self.model.save_weights(path)
            logging.info(f"Model weights saved to {path}")
            return True
            
        except Exception as e:
            logging.error(f"Error saving model: {e}")
            return False
