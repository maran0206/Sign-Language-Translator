"""Core interfaces for ISL Translator components"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional
from src.models.data_models import LandmarkFrame, SignSequence, TranslationResult


class VideoCaptureInterface(ABC):
    """Interface for video capture and preprocessing"""
    
    @abstractmethod
    def initialize_camera(self) -> bool:
        """Initialize camera and prepare for capture
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        pass
    
    @abstractmethod
    def capture_frame(self) -> Optional[any]:
        """Capture a single frame from the camera
        
        Returns:
            Optional[any]: Frame data if successful, None otherwise
        """
        pass
    
    @abstractmethod
    def release_camera(self) -> None:
        """Release camera resources and cleanup"""
        pass


class LandmarkExtractorInterface(ABC):
    """Interface for landmark extraction from video frames"""
    
    @abstractmethod
    def extract_landmarks(self, frame: any) -> Optional[LandmarkFrame]:
        """Extract 543 landmarks from a video frame
        
        Args:
            frame: Video frame to process
            
        Returns:
            Optional[LandmarkFrame]: Extracted landmarks if successful, None otherwise
        """
        pass
    
    @abstractmethod
    def normalize_coordinates(self, landmarks: LandmarkFrame) -> LandmarkFrame:
        """Normalize landmark coordinates relative to body position
        
        Args:
            landmarks: Raw landmark data
            
        Returns:
            LandmarkFrame: Normalized landmark data
        """
        pass
    
    @abstractmethod
    def validate_landmarks(self, landmarks: LandmarkFrame) -> bool:
        """Validate landmark quality and confidence
        
        Args:
            landmarks: Landmark data to validate
            
        Returns:
            bool: True if landmarks meet quality threshold, False otherwise
        """
        pass


class SequenceModelInterface(ABC):
    """Interface for temporal sequence processing and prediction"""
    
    @abstractmethod
    def add_frame(self, landmarks: LandmarkFrame) -> None:
        """Add a landmark frame to the sequence buffer
        
        Args:
            landmarks: Landmark frame to add
        """
        pass
    
    @abstractmethod
    def predict_sequence(self) -> Optional[TranslationResult]:
        """Process the current sequence and predict sign
        
        Returns:
            Optional[TranslationResult]: Prediction result if sequence is complete, None otherwise
        """
        pass
    
    @abstractmethod
    def get_confidence_scores(self) -> Dict[str, float]:
        """Get confidence scores for current prediction
        
        Returns:
            Dict[str, float]: Mapping of predicted signs to confidence scores
        """
        pass


class OutputInterface(ABC):
    """Interface for translation output and display"""
    
    @abstractmethod
    def format_translation(self, prediction: TranslationResult) -> str:
        """Format prediction into readable text
        
        Args:
            prediction: Model prediction result
            
        Returns:
            str: Formatted translation text
        """
        pass
    
    @abstractmethod
    def generate_speech(self, text: str) -> bool:
        """Convert text to speech audio
        
        Args:
            text: Text to convert to speech
            
        Returns:
            bool: True if speech generation successful, False otherwise
        """
        pass
    
    @abstractmethod
    def update_display(self, text: str) -> None:
        """Update the display with new translation text
        
        Args:
            text: Translation text to display
        """
        pass


class WebInterfaceInterface(ABC):
    """Interface for web dashboard functionality"""
    
    @abstractmethod
    def render_video_feed(self, frame: any, landmarks: Optional[LandmarkFrame] = None) -> None:
        """Render video feed with optional landmark overlay
        
        Args:
            frame: Video frame to display
            landmarks: Optional landmark data for overlay visualization
        """
        pass
    
    @abstractmethod
    def display_translation(self, text: str, confidence: float) -> None:
        """Display translation result with confidence indicator
        
        Args:
            text: Translation text
            confidence: Confidence score [0, 1]
        """
        pass
    
    @abstractmethod
    def handle_user_input(self, action: str) -> None:
        """Handle user control actions
        
        Args:
            action: User action (start, stop, configure, etc.)
        """
        pass
