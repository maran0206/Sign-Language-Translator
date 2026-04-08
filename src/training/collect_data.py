"""Data collection tool for ISL Translator.

Records hand/pose/face landmarks from webcam using MediaPipe Tasks API
and saves them as JSON files compatible with the training pipeline.

Usage:
    python -m src.training.collect_data --output data/collected --sign HELLO --samples 20
    python -m src.training.collect_data --output data/collected --interactive
"""

import argparse
import json
import os
import time
import cv2
import numpy as np
import mediapipe as mp

SEQUENCE_LENGTH = 30  # frames per sample
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models", "mediapipe")

# Global timestamp counter — must be monotonically increasing across all calls
_global_timestamp_ms = 0


def init_landmarkers():
    """Initialize MediaPipe Tasks landmarkers."""
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, "hand_landmarker.task")),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, "pose_landmarker.task")),
        running_mode=VisionRunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    face_options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODEL_DIR, "face_landmarker.task")),
        running_mode=VisionRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    hand_landmarker = HandLandmarker.create_from_options(hand_options)
    pose_landmarker = PoseLandmarker.create_from_options(pose_options)
    face_landmarker = FaceLandmarker.create_from_options(face_options)

    return hand_landmarker, pose_landmarker, face_landmarker


def make_point(x, y, z, visibility=1.0):
    return {
        "x": float(max(0.0, min(1.0, x))),
        "y": float(max(0.0, min(1.0, y))),
        "z": float(z),
        "visibility": float(max(0.0, min(1.0, visibility))),
    }


def zero_point():
    return {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0}


def extract_landmarks(hand_result, pose_result, face_result):
    """Extract landmarks from Tasks API results into serializable dicts."""
    # Hand landmarks: 21 per hand, 2 hands = 42
    hand_points = []
    if hand_result.hand_landmarks:
        for hand in hand_result.hand_landmarks[:2]:
            for lm in hand:
                hand_points.append(make_point(lm.x, lm.y, lm.z))
    # Pad to 42
    while len(hand_points) < 42:
        hand_points.append(zero_point())
    hand_points = hand_points[:42]

    # Pose landmarks: 33
    pose_points = []
    if pose_result.pose_landmarks:
        for lm in pose_result.pose_landmarks[0]:
            vis = lm.visibility if hasattr(lm, 'visibility') and lm.visibility is not None else 1.0
            pose_points.append(make_point(lm.x, lm.y, lm.z, vis))
    while len(pose_points) < 33:
        pose_points.append(zero_point())
    pose_points = pose_points[:33]

    # Face landmarks: 478 from new API, we take first 468
    face_points = []
    if face_result.face_landmarks:
        for lm in face_result.face_landmarks[0]:
            face_points.append(make_point(lm.x, lm.y, lm.z))
    while len(face_points) < 468:
        face_points.append(zero_point())
    face_points = face_points[:468]

    hand_conf = 1.0 if hand_result.hand_landmarks else 0.0
    pose_conf = 1.0 if pose_result.pose_landmarks else 0.0
    face_conf = 1.0 if face_result.face_landmarks else 0.0

    return hand_points, pose_points, face_points, hand_conf, pose_conf, face_conf


def record_sequence(cap, hand_lm, pose_lm, face_lm, label, seq_id):
    """Record one 30-frame sequence and return as a dict."""
    frames = []
    print(f"  Recording {SEQUENCE_LENGTH} frames for '{label}' (seq {seq_id})...")
    global _global_timestamp_ms

    for i in range(SEQUENCE_LENGTH):
        ret, frame = cap.read()
        if not ret:
            print("  Camera read failed, skipping.")
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        _global_timestamp_ms += 33  # ~30fps

        hand_result = hand_lm.detect_for_video(mp_image, _global_timestamp_ms)
        pose_result = pose_lm.detect_for_video(mp_image, _global_timestamp_ms)
        face_result = face_lm.detect_for_video(mp_image, _global_timestamp_ms)

        hand_pts, pose_pts, face_pts, h_c, p_c, f_c = extract_landmarks(
            hand_result, pose_result, face_result
        )

        frames.append({
            "timestamp": time.time(),
            "hand_landmarks": hand_pts,
            "pose_landmarks": pose_pts,
            "face_landmarks": face_pts,
            "confidence_scores": {"hand": h_c, "pose": p_c, "face": f_c},
            "is_valid": True,
        })

        # Show preview
        annotated = frame.copy()
        status = f"Hand:{'Y' if h_c else 'N'} Pose:{'Y' if p_c else 'N'}"
        cv2.putText(annotated, f"{label} - {i+1}/{SEQUENCE_LENGTH} {status}",
                     (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("ISL Data Collection", annotated)
        cv2.waitKey(1)

    return {
        "id": f"{label}_{seq_id}_{int(time.time())}",
        "label": label,
        "frames": frames,
    }


def save_sequence(sequence_data, output_dir):
    """Save a sequence dict as a JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{sequence_data['id']}.json"
    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w') as f:
        json.dump(sequence_data, f)
    print(f"  Saved: {filepath}")


def collect_for_sign(cap, hand_lm, pose_lm, face_lm, label, num_samples, output_dir):
    """Collect multiple samples for a single sign."""
    sign_dir = os.path.join(output_dir, label)
    collected = 0

    for i in range(num_samples):
        input(f"\n[{label}] Sample {i+1}/{num_samples} — press ENTER in terminal to start recording...")

        seq = record_sequence(cap, hand_lm, pose_lm, face_lm, label, i)
        if seq is None:
            break
        save_sequence(seq, sign_dir)
        collected += 1

    return collected


def interactive_mode(cap, hand_lm, pose_lm, face_lm, output_dir):
    """Interactive mode: prompt for sign label, record samples."""
    print("\n=== Interactive Data Collection ===")
    print("Type a sign label (e.g. HELLO), then record samples.")
    print("Type 'done' to finish.\n")

    while True:
        label = input("Sign label (or 'done'): ").strip().upper()
        if label == 'DONE' or label == '':
            break

        try:
            num = int(input(f"How many samples for '{label}'? [10]: ").strip() or "10")
        except ValueError:
            num = 10

        collected = collect_for_sign(cap, hand_lm, pose_lm, face_lm, label, num, output_dir)
        print(f"Collected {collected} samples for '{label}'")

    print("\nData collection complete.")


def main():
    parser = argparse.ArgumentParser(description="Collect ISL training data from webcam")
    parser.add_argument('--output', type=str, default='data/collected',
                        help='Output directory for collected data')
    parser.add_argument('--sign', type=str, default=None,
                        help='Sign label to collect (e.g. HELLO)')
    parser.add_argument('--samples', type=int, default=20,
                        help='Number of samples to collect per sign')
    parser.add_argument('--interactive', action='store_true',
                        help='Interactive mode: prompt for each sign')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera device ID')
    args = parser.parse_args()

    print("Initializing MediaPipe landmarkers...")
    hand_lm, pose_lm, face_lm = init_landmarkers()
    print("Landmarkers ready.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: Cannot open camera.")
        return

    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        if args.interactive:
            interactive_mode(cap, hand_lm, pose_lm, face_lm, args.output)
        elif args.sign:
            collected = collect_for_sign(cap, hand_lm, pose_lm, face_lm,
                                         args.sign.upper(), args.samples, args.output)
            print(f"\nCollected {collected} samples for '{args.sign.upper()}'")
        else:
            default_signs = ['HELLO', 'GOODBYE', 'THANK_YOU', 'PLEASE', 'YES', 'NO',
                             'A', 'B', 'C', 'D', 'E']
            for sign in default_signs:
                print(f"\n{'='*40}")
                print(f"Collecting for: {sign}")
                print(f"{'='*40}")
                collected = collect_for_sign(cap, hand_lm, pose_lm, face_lm,
                                             sign, args.samples, args.output)
                print(f"Collected {collected} samples for '{sign}'")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hand_lm.close()
        pose_lm.close()
        face_lm.close()


if __name__ == '__main__':
    main()
