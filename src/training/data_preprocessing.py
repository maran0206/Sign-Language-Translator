"""Data preprocessing for ISL training datasets"""

import numpy as np
import logging
from typing import List, Tuple, Optional, Dict
from pathlib import Path
import json
from src.models.data_models import LandmarkFrame, SignSequence, Point3D


logger = logging.getLogger(__name__)


class ISLDataPreprocessor:
    """Preprocessor for ISL training datasets"""
    
    def __init__(self, sequence_length: int = 30):
        """Initialize data preprocessor
        
        Args:
            sequence_length: Number of frames per sequence (default 30)
        """
        self.sequence_length = sequence_length
        self.vocab_mapping: Dict[str, int] = {}
        self.reverse_vocab: Dict[int, str] = {}
        
    def load_dataset(self, dataset_path: str) -> Tuple[List[SignSequence], List[str]]:
        """Load ISL dataset from directory
        
        Args:
            dataset_path: Path to dataset directory
            
        Returns:
            Tuple of (sequences, labels)
        """
        dataset_dir = Path(dataset_path)
        
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
        
        sequences = []
        labels = []
        
        # Load sequences from JSON files
        for json_file in dataset_dir.glob("**/*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                sequence = self._parse_sequence_from_json(data)
                label = data.get('label', 'unknown')
                
                if sequence:
                    sequences.append(sequence)
                    labels.append(label)
                    
            except Exception as e:
                logger.warning(f"Failed to load {json_file}: {e}")
        
        logger.info(f"Loaded {len(sequences)} sequences from {dataset_path}")
        return sequences, labels
    
    def _parse_sequence_from_json(self, data: Dict) -> Optional[SignSequence]:
        """Parse SignSequence from JSON data
        
        Args:
            data: JSON data dictionary
            
        Returns:
            SignSequence if valid, None otherwise
        """
        try:
            frames_data = data.get('frames', [])
            
            if not frames_data:
                return None
            
            sequence = SignSequence(sequence_id=data.get('id', 'unknown'))
            
            for frame_data in frames_data:
                frame = self._parse_frame_from_json(frame_data)
                if frame:
                    sequence.add_frame(frame)
            
            return sequence if len(sequence.frames) > 0 else None
            
        except Exception as e:
            logger.error(f"Error parsing sequence: {e}")
            return None
    
    def _parse_frame_from_json(self, frame_data: Dict) -> Optional[LandmarkFrame]:
        """Parse LandmarkFrame from JSON data
        
        Args:
            frame_data: Frame JSON data
            
        Returns:
            LandmarkFrame if valid, None otherwise
        """
        try:
            hand_landmarks = [
                Point3D(**p) for p in frame_data.get('hand_landmarks', [])
            ]
            pose_landmarks = [
                Point3D(**p) for p in frame_data.get('pose_landmarks', [])
            ]
            face_landmarks = [
                Point3D(**p) for p in frame_data.get('face_landmarks', [])
            ]
            
            return LandmarkFrame(
                timestamp=frame_data.get('timestamp', 0.0),
                hand_landmarks=hand_landmarks,
                pose_landmarks=pose_landmarks,
                face_landmarks=face_landmarks,
                confidence_scores=frame_data.get('confidence_scores', {}),
                is_valid=frame_data.get('is_valid', True)
            )
            
        except Exception as e:
            logger.error(f"Error parsing frame: {e}")
            return None
    
    def build_vocabulary(self, labels: List[str]) -> Dict[str, int]:
        """Build vocabulary mapping from labels
        
        Args:
            labels: List of sign labels
            
        Returns:
            Dictionary mapping labels to indices
        """
        unique_labels = sorted(set(labels))
        self.vocab_mapping = {label: idx for idx, label in enumerate(unique_labels)}
        self.reverse_vocab = {idx: label for label, idx in self.vocab_mapping.items()}
        
        logger.info(f"Built vocabulary with {len(self.vocab_mapping)} signs")
        return self.vocab_mapping
    
    def preprocess_sequences(self, sequences: List[SignSequence]) -> np.ndarray:
        """Preprocess sequences into model input format
        
        Args:
            sequences: List of SignSequence objects
            
        Returns:
            numpy array of shape (num_sequences, sequence_length, 543, 3)
        """
        preprocessed = []
        
        for sequence in sequences:
            # Pad or truncate to sequence_length
            processed_seq = self._normalize_sequence_length(sequence)
            
            # Convert to numpy array
            seq_array = self._sequence_to_array(processed_seq)
            preprocessed.append(seq_array)
        
        return np.array(preprocessed)
    
    def _normalize_sequence_length(self, sequence: SignSequence) -> SignSequence:
        """Normalize sequence to target length
        
        Args:
            sequence: Input sequence
            
        Returns:
            Sequence with normalized length
        """
        frames = sequence.frames
        
        if len(frames) == self.sequence_length:
            return sequence
        elif len(frames) < self.sequence_length:
            # Pad with last frame
            padding_needed = self.sequence_length - len(frames)
            last_frame = frames[-1] if frames else self._create_empty_frame()
            frames = frames + [last_frame] * padding_needed
        else:
            # Truncate
            frames = frames[:self.sequence_length]
        
        normalized_seq = SignSequence(sequence_id=sequence.sequence_id)
        for frame in frames:
            normalized_seq.add_frame(frame)
        
        return normalized_seq
    
    def _create_empty_frame(self) -> LandmarkFrame:
        """Create an empty landmark frame for padding
        
        Returns:
            Empty LandmarkFrame
        """
        return LandmarkFrame(
            timestamp=0.0,
            hand_landmarks=[Point3D(0, 0, 0, 0) for _ in range(42)],
            pose_landmarks=[Point3D(0, 0, 0, 0) for _ in range(33)],
            face_landmarks=[Point3D(0, 0, 0, 0) for _ in range(468)],
            confidence_scores={},
            is_valid=False
        )
    
    def _sequence_to_array(self, sequence: SignSequence) -> np.ndarray:
        """Convert SignSequence to numpy array
        
        Args:
            sequence: SignSequence to convert
            
        Returns:
            numpy array of shape (sequence_length, 543, 3)
        """
        seq_array = np.zeros((self.sequence_length, 543, 3))
        
        for frame_idx, frame in enumerate(sequence.frames[:self.sequence_length]):
            # Combine all landmarks
            all_landmarks = (
                frame.hand_landmarks + 
                frame.pose_landmarks + 
                frame.face_landmarks
            )
            
            for landmark_idx, landmark in enumerate(all_landmarks[:543]):
                seq_array[frame_idx, landmark_idx, 0] = landmark.x
                seq_array[frame_idx, landmark_idx, 1] = landmark.y
                seq_array[frame_idx, landmark_idx, 2] = landmark.z
        
        return seq_array
    
    def encode_labels(self, labels: List[str]) -> np.ndarray:
        """Encode labels to integer indices
        
        Args:
            labels: List of string labels
            
        Returns:
            numpy array of integer indices
        """
        if not self.vocab_mapping:
            self.build_vocabulary(labels)
        
        encoded = np.array([self.vocab_mapping.get(label, 0) for label in labels])
        return encoded
    
    def split_dataset(
        self, 
        sequences: np.ndarray, 
        labels: np.ndarray, 
        train_ratio: float = 0.8,
        val_ratio: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split dataset into train, validation, and test sets
        
        Args:
            sequences: Preprocessed sequences
            labels: Encoded labels
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            
        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
        """
        n_samples = len(sequences)
        indices = np.random.permutation(n_samples)
        
        train_size = int(n_samples * train_ratio)
        val_size = int(n_samples * val_ratio)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        X_train = sequences[train_indices]
        y_train = labels[train_indices]
        
        X_val = sequences[val_indices]
        y_val = labels[val_indices]
        
        X_test = sequences[test_indices]
        y_test = labels[test_indices]
        
        logger.info(f"Split dataset: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def save_vocabulary(self, output_path: str) -> None:
        """Save vocabulary mapping to file
        
        Args:
            output_path: Path to save vocabulary
        """
        with open(output_path, 'w') as f:
            json.dump(self.vocab_mapping, f, indent=2)
        
        logger.info(f"Saved vocabulary to {output_path}")
    
    def load_vocabulary(self, vocab_path: str) -> None:
        """Load vocabulary mapping from file
        
        Args:
            vocab_path: Path to vocabulary file
        """
        with open(vocab_path, 'r') as f:
            self.vocab_mapping = json.load(f)
        
        self.reverse_vocab = {idx: label for label, idx in self.vocab_mapping.items()}
        logger.info(f"Loaded vocabulary with {len(self.vocab_mapping)} signs")
