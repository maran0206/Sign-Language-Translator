"""Landmark extraction module using MediaPipe Tasks API"""

import os
import numpy as np
from typing import Optional, List, Dict
import time
import logging

from src.interfaces import LandmarkExtractorInterface
from src.models.data_models import LandmarkFrame, Point3D

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models", "mediapipe")


class LandmarkExtractorModule(LandmarkExtractorInterface):
    """Extract and process landmarks from video frames using MediaPipe Tasks API"""
    
    def __init__(self, 
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 model_complexity: int = 1):
        self.previous_frame: Optional[LandmarkFrame] = None
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._timestamp_ms = 0
        self._hand_landmarker = None
        self._pose_landmarker = None
        self._face_landmarker = None

        try:
            import mediapipe as mp
            BaseOptions = mp.tasks.BaseOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            hand_path = os.path.join(MODEL_DIR, "hand_landmarker.task")
            pose_path = os.path.join(MODEL_DIR, "pose_landmarker.task")
            face_path = os.path.join(MODEL_DIR, "face_landmarker.task")

            if os.path.exists(hand_path):
                self._hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
                    mp.tasks.vision.HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=hand_path),
                        running_mode=VisionRunningMode.VIDEO,
                        num_hands=2,
                        min_hand_detection_confidence=min_detection_confidence,
                        min_tracking_confidence=min_tracking_confidence,
                    )
                )
            if os.path.exists(pose_path):
                self._pose_landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(
                    mp.tasks.vision.PoseLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=pose_path),
                        running_mode=VisionRunningMode.VIDEO,
                        min_pose_detection_confidence=min_detection_confidence,
                        min_tracking_confidence=min_tracking_confidence,
                    )
                )
            if os.path.exists(face_path):
                self._face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
                    mp.tasks.vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=face_path),
                        running_mode=VisionRunningMode.VIDEO,
                        min_face_detection_confidence=min_detection_confidence,
                        min_tracking_confidence=min_tracking_confidence,
                    )
                )
            logger.info("MediaPipe Tasks landmarkers initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize MediaPipe landmarkers: {e}")

    def _clamp(self, v: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, v))

    def extract_landmarks(self, frame: np.ndarray) -> Optional[LandmarkFrame]:
        if frame is None or frame.size == 0:
            return None

        if self._hand_landmarker is None:
            return None

        import mediapipe as mp

        # Convert BGR to RGB
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            rgb = frame[:, :, ::-1].copy()
        else:
            rgb = frame

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += 33

        hand_result = self._hand_landmarker.detect_for_video(mp_image, self._timestamp_ms)
        pose_result = self._pose_landmarker.detect_for_video(mp_image, self._timestamp_ms) if self._pose_landmarker else None
        face_result = self._face_landmarker.detect_for_video(mp_image, self._timestamp_ms) if self._face_landmarker else None

        timestamp = time.time()
        hand_landmarks = []
        pose_landmarks = []
        face_landmarks = []
        confidence_scores = {}

        # Hands: 21 per hand, 2 hands = 42
        if hand_result and hand_result.hand_landmarks:
            for hand in hand_result.hand_landmarks[:2]:
                for lm in hand:
                    hand_landmarks.append(Point3D(
                        x=self._clamp(lm.x), y=self._clamp(lm.y), z=lm.z, visibility=1.0
                    ))
            confidence_scores['left_hand'] = 1.0
            confidence_scores['right_hand'] = 1.0 if len(hand_result.hand_landmarks) > 1 else 0.0
        else:
            confidence_scores['left_hand'] = 0.0
            confidence_scores['right_hand'] = 0.0
        while len(hand_landmarks) < 42:
            hand_landmarks.append(Point3D(x=0.0, y=0.0, z=0.0, visibility=0.0))
        hand_landmarks = hand_landmarks[:42]

        # Pose: 33
        if pose_result and pose_result.pose_landmarks:
            for lm in pose_result.pose_landmarks[0]:
                vis = lm.visibility if hasattr(lm, 'visibility') and lm.visibility is not None else 1.0
                pose_landmarks.append(Point3D(
                    x=self._clamp(lm.x), y=self._clamp(lm.y), z=lm.z, visibility=self._clamp(vis)
                ))
            confidence_scores['pose'] = 1.0
        else:
            confidence_scores['pose'] = 0.0
        while len(pose_landmarks) < 33:
            pose_landmarks.append(Point3D(x=0.0, y=0.0, z=0.0, visibility=0.0))
        pose_landmarks = pose_landmarks[:33]

        # Face: 468
        if face_result and face_result.face_landmarks:
            for lm in face_result.face_landmarks[0]:
                face_landmarks.append(Point3D(
                    x=self._clamp(lm.x), y=self._clamp(lm.y), z=lm.z, visibility=1.0
                ))
            confidence_scores['face'] = 1.0
        else:
            confidence_scores['face'] = 0.0
        while len(face_landmarks) < 468:
            face_landmarks.append(Point3D(x=0.0, y=0.0, z=0.0, visibility=0.0))
        face_landmarks = face_landmarks[:468]

        landmark_frame = LandmarkFrame(
            timestamp=timestamp,
            hand_landmarks=hand_landmarks,
            pose_landmarks=pose_landmarks,
            face_landmarks=face_landmarks,
            confidence_scores=confidence_scores,
            is_valid=True
        )

        if not landmark_frame.validate_landmark_count():
            return None

        self.previous_frame = landmark_frame
        return landmark_frame
    
    def normalize_coordinates(self, landmarks: LandmarkFrame) -> LandmarkFrame:
        """Normalize landmark coordinates relative to body position
        
        This makes landmarks position-invariant by normalizing relative to
        the torso center and shoulder width.
        
        Args:
            landmarks: Raw landmark data
            
        Returns:
            LandmarkFrame: Normalized landmark data
        """
        if not landmarks.pose_landmarks or len(landmarks.pose_landmarks) < 33:
            return landmarks
        
        # Get reference points from pose landmarks
        # MediaPipe pose landmark indices:
        # 11: left shoulder, 12: right shoulder
        # 23: left hip, 24: right hip
        left_shoulder = landmarks.pose_landmarks[11]
        right_shoulder = landmarks.pose_landmarks[12]
        left_hip = landmarks.pose_landmarks[23]
        right_hip = landmarks.pose_landmarks[24]
        
        # Calculate torso center (midpoint between shoulders and hips)
        center_x = (left_shoulder.x + right_shoulder.x + left_hip.x + right_hip.x) / 4
        center_y = (left_shoulder.y + right_shoulder.y + left_hip.y + right_hip.y) / 4
        center_z = (left_shoulder.z + right_shoulder.z + left_hip.z + right_hip.z) / 4
        
        # Calculate shoulder width for scale normalization
        shoulder_width = np.sqrt(
            (right_shoulder.x - left_shoulder.x) ** 2 +
            (right_shoulder.y - left_shoulder.y) ** 2 +
            (right_shoulder.z - left_shoulder.z) ** 2
        )
        
        # Avoid division by zero
        if shoulder_width < 0.01:
            shoulder_width = 0.1
        
        # Normalize all landmarks
        normalized_hand_landmarks = []
        for landmark in landmarks.hand_landmarks:
            # Normalize and clamp to [0, 1] range
            norm_x = (landmark.x - center_x) / shoulder_width + 0.5
            norm_y = (landmark.y - center_y) / shoulder_width + 0.5
            normalized_hand_landmarks.append(Point3D(
                x=max(0.0, min(1.0, norm_x)),
                y=max(0.0, min(1.0, norm_y)),
                z=(landmark.z - center_z) / shoulder_width,
                visibility=landmark.visibility
            ))
        
        normalized_pose_landmarks = []
        for landmark in landmarks.pose_landmarks:
            norm_x = (landmark.x - center_x) / shoulder_width + 0.5
            norm_y = (landmark.y - center_y) / shoulder_width + 0.5
            normalized_pose_landmarks.append(Point3D(
                x=max(0.0, min(1.0, norm_x)),
                y=max(0.0, min(1.0, norm_y)),
                z=(landmark.z - center_z) / shoulder_width,
                visibility=landmark.visibility
            ))
        
        normalized_face_landmarks = []
        for landmark in landmarks.face_landmarks:
            norm_x = (landmark.x - center_x) / shoulder_width + 0.5
            norm_y = (landmark.y - center_y) / shoulder_width + 0.5
            normalized_face_landmarks.append(Point3D(
                x=max(0.0, min(1.0, norm_x)),
                y=max(0.0, min(1.0, norm_y)),
                z=(landmark.z - center_z) / shoulder_width,
                visibility=landmark.visibility
            ))
        
        return LandmarkFrame(
            timestamp=landmarks.timestamp,
            hand_landmarks=normalized_hand_landmarks,
            pose_landmarks=normalized_pose_landmarks,
            face_landmarks=normalized_face_landmarks,
            confidence_scores=landmarks.confidence_scores,
            is_valid=landmarks.is_valid
        )
    
    def validate_landmarks(self, landmarks: LandmarkFrame) -> bool:
        """Validate landmark quality and confidence
        
        Checks:
        - Overall confidence scores
        - Percentage of low-visibility landmarks
        - Landmark count
        
        Args:
            landmarks: Landmark data to validate
            
        Returns:
            bool: True if landmarks meet quality threshold, False otherwise
        """
        # Check landmark count
        if not landmarks.validate_landmark_count():
            return False
        
        # Check overall confidence scores
        avg_confidence = sum(landmarks.confidence_scores.values()) / len(landmarks.confidence_scores)
        if avg_confidence < 0.6:
            return False
        
        # Count low-visibility landmarks
        all_landmarks = (landmarks.hand_landmarks + 
                        landmarks.pose_landmarks + 
                        landmarks.face_landmarks)
        
        low_visibility_count = sum(1 for lm in all_landmarks if lm.visibility < 0.5)
        low_visibility_percentage = low_visibility_count / len(all_landmarks)
        
        # Reject if more than 30% of landmarks have low visibility
        if low_visibility_percentage > 0.3:
            return False
        
        return True
    
    def interpolate_missing_landmarks(self, current_frame: LandmarkFrame) -> LandmarkFrame:
        """Interpolate missing landmarks from previous frames
        
        Args:
            current_frame: Current frame with potentially missing landmarks
            
        Returns:
            LandmarkFrame: Frame with interpolated landmarks
        """
        if self.previous_frame is None:
            return current_frame
        
        # Interpolate hand landmarks
        interpolated_hand = []
        for i, landmark in enumerate(current_frame.hand_landmarks):
            if landmark.visibility < 0.5 and i < len(self.previous_frame.hand_landmarks):
                # Use previous frame's landmark
                prev_landmark = self.previous_frame.hand_landmarks[i]
                interpolated_hand.append(Point3D(
                    x=prev_landmark.x,
                    y=prev_landmark.y,
                    z=prev_landmark.z,
                    visibility=prev_landmark.visibility * 0.8  # Reduce confidence
                ))
            else:
                interpolated_hand.append(landmark)
        
        # Interpolate pose landmarks
        interpolated_pose = []
        for i, landmark in enumerate(current_frame.pose_landmarks):
            if landmark.visibility < 0.5 and i < len(self.previous_frame.pose_landmarks):
                prev_landmark = self.previous_frame.pose_landmarks[i]
                interpolated_pose.append(Point3D(
                    x=prev_landmark.x,
                    y=prev_landmark.y,
                    z=prev_landmark.z,
                    visibility=prev_landmark.visibility * 0.8
                ))
            else:
                interpolated_pose.append(landmark)
        
        # Interpolate face landmarks
        interpolated_face = []
        for i, landmark in enumerate(current_frame.face_landmarks):
            if landmark.visibility < 0.5 and i < len(self.previous_frame.face_landmarks):
                prev_landmark = self.previous_frame.face_landmarks[i]
                interpolated_face.append(Point3D(
                    x=prev_landmark.x,
                    y=prev_landmark.y,
                    z=prev_landmark.z,
                    visibility=prev_landmark.visibility * 0.8
                ))
            else:
                interpolated_face.append(landmark)
        
        return LandmarkFrame(
            timestamp=current_frame.timestamp,
            hand_landmarks=interpolated_hand,
            pose_landmarks=interpolated_pose,
            face_landmarks=interpolated_face,
            confidence_scores=current_frame.confidence_scores,
            is_valid=current_frame.is_valid
        )
    
    def __del__(self):
        """Cleanup MediaPipe resources"""
        for lm in [self._hand_landmarker, self._pose_landmarker, self._face_landmarker]:
            if lm is not None:
                try:
                    lm.close()
                except Exception:
                    pass
