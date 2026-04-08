"""Web interface implementation for ISL Translator dashboard"""

import asyncio
import json
import base64
from typing import Optional, Dict, Any
import cv2
import numpy as np

from src.interfaces import WebInterfaceInterface
from src.models.data_models import LandmarkFrame


class WebDashboardInterface(WebInterfaceInterface):
    """Implementation of web dashboard interface"""
    
    def __init__(self):
        self.current_frame = None
        self.current_landmarks = None
        self.translation_text = ""
        self.confidence_score = 0.0
        self.session_active = False
        self.websocket_connections = {}
        self.display_config = {
            'font_size': 24,
            'high_contrast': False,
            'show_landmarks': True,
            'show_confidence': True
        }
    
    def render_video_feed(self, frame: Any, landmarks: Optional[LandmarkFrame] = None) -> None:
        """Render video feed with optional landmark overlay
        
        Args:
            frame: Video frame to display
            landmarks: Optional landmark data for overlay visualization
        """
        self.current_frame = frame
        self.current_landmarks = landmarks
        
        if landmarks and self.display_config['show_landmarks']:
            self._draw_landmark_overlay(frame, landmarks)
    
    def display_translation(self, text: str, confidence: float) -> None:
        """Display translation result with confidence indicator
        
        Args:
            text: Translation text
            confidence: Confidence score [0, 1]
        """
        self.translation_text = text
        self.confidence_score = confidence
        
        # Format text based on confidence
        if confidence < 0.7:
            self.translation_text = f"Possibly: {text}"
        
        # Broadcast to connected WebSocket clients
        self._broadcast_translation_update()
    
    def handle_user_input(self, action: str) -> None:
        """Handle user control actions
        
        Args:
            action: User action (start, stop, configure, etc.)
        """
        if action == "start":
            self.session_active = True
            self._broadcast_session_status("started")
        elif action == "stop":
            self.session_active = False
            self._broadcast_session_status("stopped")
        elif action == "clear_history":
            self.translation_text = ""
            self._broadcast_translation_update()
        elif action.startswith("config_"):
            self._handle_config_update(action)
    
    def _draw_landmark_overlay(self, frame: Any, landmarks: LandmarkFrame) -> None:
        """Draw landmark points on the video frame"""
        if not isinstance(frame, np.ndarray):
            return
        
        height, width = frame.shape[:2]
        
        # Draw hand landmarks
        for point in landmarks.hand_landmarks:
            if point.visibility > 0.5:  # Only draw visible landmarks
                x = int(point.x * width)
                y = int(point.y * height)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
        
        # Draw pose landmarks
        for point in landmarks.pose_landmarks:
            if point.visibility > 0.5:
                x = int(point.x * width)
                y = int(point.y * height)
                cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)
        
        # Draw face landmarks (subset for performance)
        face_subset = landmarks.face_landmarks[::10]  # Every 10th point
        for point in face_subset:
            if point.visibility > 0.5:
                x = int(point.x * width)
                y = int(point.y * height)
                cv2.circle(frame, (x, y), 1, (0, 0, 255), -1)
    
    def _broadcast_translation_update(self) -> None:
        """Broadcast translation update to all connected clients"""
        message = {
            "type": "translation_update",
            "text": self.translation_text,
            "confidence": self.confidence_score,
            "show_confidence": self.display_config['show_confidence']
        }
        self._broadcast_message(message)
    
    def _broadcast_session_status(self, status: str) -> None:
        """Broadcast session status change to all connected clients"""
        message = {
            "type": "session_status",
            "status": status,
            "active": self.session_active
        }
        self._broadcast_message(message)
    
    def _broadcast_message(self, message: Dict[str, Any]) -> None:
        """Broadcast message to all WebSocket connections"""
        # This would be implemented with actual WebSocket connections
        # For now, we store the message for retrieval
        pass
    
    def _handle_config_update(self, action: str) -> None:
        """Handle configuration updates from user actions"""
        if action == "config_toggle_landmarks":
            self.display_config['show_landmarks'] = not self.display_config['show_landmarks']
        elif action == "config_toggle_confidence":
            self.display_config['show_confidence'] = not self.display_config['show_confidence']
        elif action == "config_toggle_contrast":
            self.display_config['high_contrast'] = not self.display_config['high_contrast']
        elif action.startswith("config_font_size_"):
            size = int(action.split("_")[-1])
            self.display_config['font_size'] = max(16, min(48, size))
    
    def get_current_frame_base64(self) -> Optional[str]:
        """Get current frame as base64 encoded string for web display"""
        if self.current_frame is None:
            return None
        
        try:
            # Encode frame as JPEG
            _, buffer = cv2.imencode('.jpg', self.current_frame)
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            return frame_base64
        except Exception:
            return None
    
    def get_display_config(self) -> Dict[str, Any]:
        """Get current display configuration"""
        return self.display_config.copy()
    
    def update_display_config(self, config: Dict[str, Any]) -> None:
        """Update display configuration"""
        for key, value in config.items():
            if key in self.display_config:
                self.display_config[key] = value
    
    def get_translation_data(self) -> Dict[str, Any]:
        """Get current translation data for display"""
        return {
            "text": self.translation_text,
            "confidence": self.confidence_score,
            "font_size": self.display_config['font_size'],
            "high_contrast": self.display_config['high_contrast'],
            "show_confidence": self.display_config['show_confidence']
        }
    
    def is_session_active(self) -> bool:
        """Check if translation session is currently active"""
        return self.session_active
    
    def reset_session(self) -> None:
        """Reset session state"""
        self.session_active = False
        self.translation_text = ""
        self.confidence_score = 0.0
        self.current_frame = None
        self.current_landmarks = None