"""Multiple person detection and primary signer selection"""

import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from src.models.data_models import LandmarkFrame, Point3D


@dataclass
class PersonDetection:
    """Represents a detected person with their landmarks"""
    person_id: int
    landmarks: LandmarkFrame
    proximity_score: float
    centrality_score: float
    confidence_score: float
    overall_score: float


class PersonSelector:
    """Handles multiple person detection and primary signer selection"""
    
    def __init__(self, 
                 proximity_weight: float = 0.4,
                 centrality_weight: float = 0.4,
                 confidence_weight: float = 0.2):
        """Initialize person selector
        
        Args:
            proximity_weight: Weight for proximity scoring (0-1)
            centrality_weight: Weight for centrality scoring (0-1)
            confidence_weight: Weight for confidence scoring (0-1)
        """
        self.proximity_weight = proximity_weight
        self.centrality_weight = centrality_weight
        self.confidence_weight = confidence_weight
        
        # Tracking
        self.selected_person_id: Optional[int] = None
        self.tracking_history: List[int] = []
        self.max_history = 30  # Track last 30 frames
    
    def detect_multiple_people(self, landmarks: LandmarkFrame) -> bool:
        """Detect if multiple people are present in the frame
        
        This is a simplified implementation. In a full system, this would
        use MediaPipe's multi-person detection or analyze landmark clusters.
        
        Args:
            landmarks: Landmark frame to analyze
            
        Returns:
            bool: True if multiple people detected, False otherwise
        """
        # Check for duplicate or conflicting pose landmarks
        # In real implementation, MediaPipe would provide separate landmark sets per person
        
        # For now, we check if landmarks show unusual patterns that might indicate
        # multiple people (e.g., very low confidence, inconsistent positions)
        if not landmarks.pose_landmarks:
            return False
        
        # Check for unusual landmark distributions
        # Multiple people might cause landmarks to be spread across frame
        x_coords = [p.x for p in landmarks.pose_landmarks if p.visibility > 0.5]
        
        if len(x_coords) < 10:
            return False
        
        # Calculate spread of landmarks
        x_std = np.std(x_coords)
        
        # High standard deviation might indicate multiple people
        # This is a heuristic and would need tuning
        return x_std > 0.35
    
    def select_primary_signer(self, 
                             person_detections: List[LandmarkFrame],
                             frame_width: int = 640,
                             frame_height: int = 480) -> Tuple[Optional[LandmarkFrame], bool]:
        """Select primary signer from multiple detected people
        
        Args:
            person_detections: List of landmark frames for each detected person
            frame_width: Width of video frame
            frame_height: Height of video frame
            
        Returns:
            Tuple[Optional[LandmarkFrame], bool]: (selected landmarks, needs_clarification)
        """
        if not person_detections:
            return None, False
        
        if len(person_detections) == 1:
            # Only one person, no selection needed
            self.selected_person_id = 0
            return person_detections[0], False
        
        # Score each person
        scored_detections = []
        for i, landmarks in enumerate(person_detections):
            proximity = self._calculate_proximity_score(landmarks, frame_width, frame_height)
            centrality = self._calculate_centrality_score(landmarks, frame_width, frame_height)
            confidence = self._calculate_confidence_score(landmarks)
            
            overall = (
                proximity * self.proximity_weight +
                centrality * self.centrality_weight +
                confidence * self.confidence_weight
            )
            
            detection = PersonDetection(
                person_id=i,
                landmarks=landmarks,
                proximity_score=proximity,
                centrality_score=centrality,
                confidence_score=confidence,
                overall_score=overall
            )
            scored_detections.append(detection)
        
        # Sort by overall score
        scored_detections.sort(key=lambda x: x.overall_score, reverse=True)
        
        # Check if top two scores are very close (ambiguous)
        needs_clarification = False
        if len(scored_detections) >= 2:
            score_diff = scored_detections[0].overall_score - scored_detections[1].overall_score
            if score_diff < 0.15:  # Scores within 15% are considered ambiguous
                needs_clarification = True
        
        # Select top-scored person
        selected = scored_detections[0]
        self.selected_person_id = selected.person_id
        self._update_tracking_history(selected.person_id)
        
        return selected.landmarks, needs_clarification
    
    def _calculate_proximity_score(self, 
                                   landmarks: LandmarkFrame,
                                   frame_width: int,
                                   frame_height: int) -> float:
        """Calculate proximity score (closer to camera = higher score)
        
        Args:
            landmarks: Landmark frame
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            float: Proximity score (0-1)
        """
        if not landmarks.pose_landmarks or len(landmarks.pose_landmarks) < 12:
            return 0.0
        
        # Use shoulder width as proxy for distance
        # Larger shoulder width in frame = closer to camera
        left_shoulder = landmarks.pose_landmarks[11]
        right_shoulder = landmarks.pose_landmarks[12]
        
        shoulder_width_pixels = abs(right_shoulder.x - left_shoulder.x) * frame_width
        
        # Normalize to 0-1 range (assume max shoulder width is 200 pixels)
        max_shoulder_width = 200
        proximity = min(shoulder_width_pixels / max_shoulder_width, 1.0)
        
        return proximity
    
    def _calculate_centrality_score(self,
                                    landmarks: LandmarkFrame,
                                    frame_width: int,
                                    frame_height: int) -> float:
        """Calculate centrality score (centered in frame = higher score)
        
        Args:
            landmarks: Landmark frame
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            float: Centrality score (0-1)
        """
        if not landmarks.pose_landmarks or len(landmarks.pose_landmarks) < 24:
            return 0.0
        
        # Calculate center of person (average of shoulders and hips)
        left_shoulder = landmarks.pose_landmarks[11]
        right_shoulder = landmarks.pose_landmarks[12]
        left_hip = landmarks.pose_landmarks[23]
        right_hip = landmarks.pose_landmarks[24]
        
        person_center_x = (left_shoulder.x + right_shoulder.x + left_hip.x + right_hip.x) / 4
        person_center_y = (left_shoulder.y + right_shoulder.y + left_hip.y + right_hip.y) / 4
        
        # Frame center is at (0.5, 0.5) in normalized coordinates
        frame_center_x = 0.5
        frame_center_y = 0.5
        
        # Calculate distance from center
        distance = np.sqrt(
            (person_center_x - frame_center_x) ** 2 +
            (person_center_y - frame_center_y) ** 2
        )
        
        # Convert distance to score (closer to center = higher score)
        # Max distance from center is ~0.7 (corner to center)
        centrality = max(0.0, 1.0 - (distance / 0.7))
        
        return centrality
    
    def _calculate_confidence_score(self, landmarks: LandmarkFrame) -> float:
        """Calculate overall confidence score for landmarks
        
        Args:
            landmarks: Landmark frame
            
        Returns:
            float: Confidence score (0-1)
        """
        if not landmarks.confidence_scores:
            return 0.0
        
        # Average of all confidence scores
        return sum(landmarks.confidence_scores.values()) / len(landmarks.confidence_scores)
    
    def _update_tracking_history(self, person_id: int):
        """Update tracking history with selected person
        
        Args:
            person_id: ID of selected person
        """
        self.tracking_history.append(person_id)
        
        # Maintain max history size
        if len(self.tracking_history) > self.max_history:
            self.tracking_history = self.tracking_history[-self.max_history:]
    
    def get_tracking_consistency(self) -> float:
        """Get consistency of person tracking over recent frames
        
        Returns:
            float: Consistency score (0-1), 1.0 means same person tracked consistently
        """
        if not self.tracking_history:
            return 0.0
        
        if len(self.tracking_history) == 1:
            return 1.0
        
        # Calculate what percentage of recent frames tracked the same person
        most_common_id = max(set(self.tracking_history), key=self.tracking_history.count)
        consistency = self.tracking_history.count(most_common_id) / len(self.tracking_history)
        
        return consistency
    
    def should_request_clarification(self, 
                                    person_detections: List[LandmarkFrame],
                                    frame_width: int = 640,
                                    frame_height: int = 480) -> Tuple[bool, str]:
        """Determine if user clarification is needed
        
        Args:
            person_detections: List of detected people
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            Tuple[bool, str]: (needs_clarification, clarification_message)
        """
        if len(person_detections) <= 1:
            return False, ""
        
        # Select primary signer
        _, ambiguous = self.select_primary_signer(person_detections, frame_width, frame_height)
        
        if ambiguous:
            message = (
                f"Multiple people detected ({len(person_detections)} people). "
                "Please ensure the primary signer is centered and closest to the camera."
            )
            return True, message
        
        # Check tracking consistency
        consistency = self.get_tracking_consistency()
        if consistency < 0.7:  # Less than 70% consistency
            message = (
                "Tracking is inconsistent. "
                "Please ensure only one person is signing in the frame."
            )
            return True, message
        
        return False, ""
    
    def reset_tracking(self):
        """Reset tracking history"""
        self.selected_person_id = None
        self.tracking_history.clear()
    
    def get_tracking_info(self) -> Dict[str, any]:
        """Get current tracking information
        
        Returns:
            Dict[str, any]: Tracking information
        """
        return {
            "selected_person_id": self.selected_person_id,
            "tracking_consistency": self.get_tracking_consistency(),
            "history_length": len(self.tracking_history),
            "recent_selections": self.tracking_history[-10:] if self.tracking_history else []
        }
