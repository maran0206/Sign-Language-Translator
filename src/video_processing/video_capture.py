"""Video capture module using OpenCV for ISL Translator"""

import cv2
import numpy as np
from typing import Optional, Tuple
import logging
from src.interfaces import VideoCaptureInterface


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoCaptureModule(VideoCaptureInterface):
    """Video capture and preprocessing using OpenCV
    
    Handles camera initialization, frame capture at 30+ FPS,
    and preprocessing for MediaPipe compatibility.
    """
    
    def __init__(self, camera_id: int = 0, target_fps: int = 30):
        """Initialize video capture module
        
        Args:
            camera_id: Camera device ID (default 0 for primary camera)
            target_fps: Target frames per second (default 30)
        """
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.capture: Optional[cv2.VideoCapture] = None
        self.is_initialized = False
        
    def initialize_camera(self) -> bool:
        """Initialize camera and prepare for capture
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        try:
            # Release any existing capture
            if self.capture is not None:
                self.capture.release()
            
            # Initialize camera
            self.capture = cv2.VideoCapture(self.camera_id)
            
            if not self.capture.isOpened():
                logger.error(f"Failed to open camera {self.camera_id}")
                return False
            
            # Set camera properties for optimal performance
            self.capture.set(cv2.CAP_PROP_FPS, self.target_fps)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            # Verify camera is working by reading a test frame
            ret, _ = self.capture.read()
            if not ret:
                logger.error("Camera opened but cannot read frames")
                self.capture.release()
                self.capture = None
                return False
            
            self.is_initialized = True
            logger.info(f"Camera {self.camera_id} initialized successfully at {self.target_fps} FPS")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing camera: {str(e)}")
            if self.capture is not None:
                self.capture.release()
                self.capture = None
            return False
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame from the camera
        
        Returns:
            Optional[np.ndarray]: Preprocessed frame if successful, None otherwise
        """
        if not self.is_initialized or self.capture is None:
            logger.error("Camera not initialized. Call initialize_camera() first.")
            return None
        
        try:
            ret, frame = self.capture.read()
            
            if not ret or frame is None:
                logger.warning("Failed to capture frame")
                return None
            
            # Preprocess frame for MediaPipe compatibility
            processed_frame = self._preprocess_frame(frame)
            return processed_frame
            
        except Exception as e:
            logger.error(f"Error capturing frame: {str(e)}")
            return None
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for MediaPipe compatibility
        
        Args:
            frame: Raw frame from camera
            
        Returns:
            np.ndarray: Preprocessed frame
        """
        # Convert BGR to RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Ensure frame is writable (required by MediaPipe)
        rgb_frame.flags.writeable = True
        
        return rgb_frame
    
    def release_camera(self) -> None:
        """Release camera resources and cleanup"""
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            self.is_initialized = False
            logger.info(f"Camera {self.camera_id} released")
    
    def get_frame_dimensions(self) -> Optional[Tuple[int, int]]:
        """Get current frame dimensions
        
        Returns:
            Optional[Tuple[int, int]]: (width, height) if camera initialized, None otherwise
        """
        if not self.is_initialized or self.capture is None:
            return None
        
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)
    
    def get_actual_fps(self) -> Optional[float]:
        """Get actual FPS from camera
        
        Returns:
            Optional[float]: Actual FPS if camera initialized, None otherwise
        """
        if not self.is_initialized or self.capture is None:
            return None
        
        return self.capture.get(cv2.CAP_PROP_FPS)
    
    def __enter__(self):
        """Context manager entry"""
        self.initialize_camera()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.release_camera()
