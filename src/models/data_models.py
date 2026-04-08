"""Core data models for ISL Translator"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Any, Optional
from enum import Enum
import json
import time


class SignType(Enum):
    """Type of sign language gesture"""
    STATIC = "fingerspelling"  # Individual letters
    DYNAMIC = "gesture"        # Complete words/phrases


@dataclass
class Point3D:
    """3D point with normalized coordinates"""
    x: float  # Normalized coordinate [0, 1]
    y: float  # Normalized coordinate [0, 1]
    z: float  # Depth relative to wrist
    visibility: float  # Confidence score [0, 1]
    
    def __post_init__(self):
        """Validate coordinate ranges"""
        if not (0 <= self.x <= 1):
            raise ValueError(f"x coordinate must be in [0, 1], got {self.x}")
        if not (0 <= self.y <= 1):
            raise ValueError(f"y coordinate must be in [0, 1], got {self.y}")
        if not (0 <= self.visibility <= 1):
            raise ValueError(f"visibility must be in [0, 1], got {self.visibility}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Point3D':
        """Create Point3D from dictionary"""
        return cls(**data)


@dataclass
class LandmarkFrame:
    """Single frame of landmark data"""
    timestamp: float
    hand_landmarks: List[Point3D] = field(default_factory=list)  # 21 points per hand (42 total)
    pose_landmarks: List[Point3D] = field(default_factory=list)  # 33 points
    face_landmarks: List[Point3D] = field(default_factory=list)  # 468 points
    confidence_scores: Dict[str, float] = field(default_factory=dict)
    is_valid: bool = True
    
    def total_landmarks(self) -> int:
        """Get total number of landmarks in frame"""
        return len(self.hand_landmarks) + len(self.pose_landmarks) + len(self.face_landmarks)
    
    def validate_landmark_count(self) -> bool:
        """Validate that frame has expected 543 landmarks"""
        return self.total_landmarks() == 543
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'timestamp': self.timestamp,
            'hand_landmarks': [point.to_dict() for point in self.hand_landmarks],
            'pose_landmarks': [point.to_dict() for point in self.pose_landmarks],
            'face_landmarks': [point.to_dict() for point in self.face_landmarks],
            'confidence_scores': self.confidence_scores,
            'is_valid': self.is_valid
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LandmarkFrame':
        """Create LandmarkFrame from dictionary"""
        return cls(
            timestamp=data['timestamp'],
            hand_landmarks=[Point3D.from_dict(p) for p in data['hand_landmarks']],
            pose_landmarks=[Point3D.from_dict(p) for p in data['pose_landmarks']],
            face_landmarks=[Point3D.from_dict(p) for p in data['face_landmarks']],
            confidence_scores=data['confidence_scores'],
            is_valid=data['is_valid']
        )


@dataclass
class SignSequence:
    """Sequence of landmark frames representing a sign"""
    frames: List[LandmarkFrame] = field(default_factory=list)
    duration: float = 1.0  # 1.0 second
    sequence_id: str = ""
    start_timestamp: float = 0.0
    end_timestamp: float = 0.0
    
    def is_complete(self) -> bool:
        """Check if sequence has 30 frames"""
        return len(self.frames) == 30
    
    def add_frame(self, frame: LandmarkFrame) -> None:
        """Add frame to sequence"""
        if len(self.frames) == 0:
            self.start_timestamp = frame.timestamp
        self.frames.append(frame)
        self.end_timestamp = frame.timestamp
        self.duration = self.end_timestamp - self.start_timestamp
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'frames': [frame.to_dict() for frame in self.frames],
            'duration': self.duration,
            'sequence_id': self.sequence_id,
            'start_timestamp': self.start_timestamp,
            'end_timestamp': self.end_timestamp
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SignSequence':
        """Create SignSequence from dictionary"""
        return cls(
            frames=[LandmarkFrame.from_dict(f) for f in data['frames']],
            duration=data['duration'],
            sequence_id=data['sequence_id'],
            start_timestamp=data['start_timestamp'],
            end_timestamp=data['end_timestamp']
        )


@dataclass
class TranslationResult:
    """Result of sign translation"""
    predicted_text: str
    confidence_score: float
    sign_type: SignType
    processing_time: float
    alternative_predictions: List[Tuple[str, float]] = field(default_factory=list)
    
    def __post_init__(self):
        """Validate confidence score"""
        if not (0 <= self.confidence_score <= 1):
            raise ValueError(f"confidence_score must be in [0, 1], got {self.confidence_score}")
    
    def is_uncertain(self) -> bool:
        """Check if prediction has low confidence"""
        return self.confidence_score < 0.7
    
    def format_with_uncertainty(self) -> str:
        """Format text with uncertainty indicator if needed"""
        if self.is_uncertain():
            return f"Possibly: {self.predicted_text}"
        return self.predicted_text
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'predicted_text': self.predicted_text,
            'confidence_score': self.confidence_score,
            'sign_type': self.sign_type.value,
            'processing_time': self.processing_time,
            'alternative_predictions': self.alternative_predictions
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TranslationResult':
        """Create TranslationResult from dictionary"""
        return cls(
            predicted_text=data['predicted_text'],
            confidence_score=data['confidence_score'],
            sign_type=SignType(data['sign_type']),
            processing_time=data['processing_time'],
            alternative_predictions=data['alternative_predictions']
        )


class SequenceBuffer:
    """Sliding window buffer for managing 30-frame sequences"""
    
    def __init__(self, max_frames: int = 30):
        """Initialize sequence buffer
        
        Args:
            max_frames: Maximum number of frames to keep (default 30)
        """
        self.max_frames = max_frames
        self.frames: List[LandmarkFrame] = []
        self._sequence_counter = 0
    
    def add_frame(self, frame: LandmarkFrame) -> None:
        """Add frame to buffer, maintaining sliding window
        
        Args:
            frame: Landmark frame to add
        """
        self.frames.append(frame)
        
        # Remove oldest frame if buffer exceeds max size
        if len(self.frames) > self.max_frames:
            self.frames.pop(0)
    
    def is_complete(self) -> bool:
        """Check if buffer has enough frames for a complete sequence
        
        Returns:
            bool: True if buffer has exactly max_frames frames
        """
        return len(self.frames) == self.max_frames
    
    def get_sequence(self) -> Optional[SignSequence]:
        """Get current sequence if complete
        
        Returns:
            Optional[SignSequence]: Complete sequence if available, None otherwise
        """
        if not self.is_complete():
            return None
        
        self._sequence_counter += 1
        sequence = SignSequence(
            frames=self.frames.copy(),
            sequence_id=f"seq_{self._sequence_counter}_{int(time.time())}"
        )
        
        # Calculate duration and timestamps
        if self.frames:
            sequence.start_timestamp = self.frames[0].timestamp
            sequence.end_timestamp = self.frames[-1].timestamp
            sequence.duration = sequence.end_timestamp - sequence.start_timestamp
        
        return sequence
    
    def clear(self) -> None:
        """Clear all frames from buffer"""
        self.frames.clear()
    
    def get_frame_count(self) -> int:
        """Get current number of frames in buffer
        
        Returns:
            int: Number of frames currently in buffer
        """
        return len(self.frames)
    
    def get_memory_usage(self) -> int:
        """Estimate memory usage of buffer in bytes
        
        Returns:
            int: Estimated memory usage in bytes
        """
        # Rough estimate: each Point3D is ~32 bytes (4 floats * 8 bytes)
        # Each LandmarkFrame has 543 points + metadata
        bytes_per_frame = 543 * 32 + 100  # 100 bytes for metadata
        return len(self.frames) * bytes_per_frame
