"""Generate synthetic training data for ISL Translator.

Creates fake but structurally valid landmark sequences so you can test
the full training pipeline without a webcam. Each sign gets a distinct
"signature" pattern in the hand landmarks so the model has something
learnable.

Usage:
    python -m src.training.generate_synthetic_data --output data/synthetic --samples 50
"""

import argparse
import json
import os
import time
import numpy as np


SEQUENCE_LENGTH = 30
NUM_HAND_LANDMARKS = 42   # 21 per hand
NUM_POSE_LANDMARKS = 33
NUM_FACE_LANDMARKS = 468
TOTAL_LANDMARKS = NUM_HAND_LANDMARKS + NUM_POSE_LANDMARKS + NUM_FACE_LANDMARKS  # 543

# Signs to generate data for
SIGNS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z',
    'HELLO', 'GOODBYE', 'THANK_YOU', 'PLEASE', 'YES', 'NO',
    'SORRY', 'HELP', 'WATER', 'FOOD', 'HOME', 'WORK',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
]


def generate_sign_signature(sign_label, rng):
    """Generate a unique base pattern for a sign.

    Each sign gets a deterministic seed-based "center" for hand landmarks
    so the model can learn to distinguish them.
    """
    seed = hash(sign_label) % (2**31)
    sign_rng = np.random.RandomState(seed)
    # Base hand positions unique to this sign
    hand_base = sign_rng.uniform(0.2, 0.8, size=(NUM_HAND_LANDMARKS, 3))
    return hand_base


def make_point(x, y, z, visibility=0.9):
    return {
        "x": float(np.clip(x, 0.0, 1.0)),
        "y": float(np.clip(y, 0.0, 1.0)),
        "z": float(z),
        "visibility": float(np.clip(visibility, 0.0, 1.0)),
    }


def generate_sequence(sign_label, seq_id, rng):
    """Generate one synthetic 30-frame sequence for a sign."""
    hand_base = generate_sign_signature(sign_label, rng)
    noise_scale = 0.03  # small jitter per frame

    frames = []
    t0 = time.time()

    for i in range(SEQUENCE_LENGTH):
        timestamp = t0 + i * (1.0 / 30.0)

        # Hand landmarks: base pattern + noise + slight temporal drift
        drift = np.sin(i / SEQUENCE_LENGTH * np.pi) * 0.02
        hand_points = []
        for j in range(NUM_HAND_LANDMARKS):
            x = hand_base[j, 0] + rng.normal(0, noise_scale) + drift
            y = hand_base[j, 1] + rng.normal(0, noise_scale)
            z = hand_base[j, 2] + rng.normal(0, noise_scale * 0.5)
            hand_points.append(make_point(x, y, z))

        # Pose landmarks: centered body, mostly static
        pose_points = []
        for j in range(NUM_POSE_LANDMARKS):
            x = 0.5 + rng.normal(0, 0.05)
            y = 0.3 + j * (0.4 / NUM_POSE_LANDMARKS) + rng.normal(0, 0.01)
            z = rng.normal(0, 0.02)
            pose_points.append(make_point(x, y, z))

        # Face landmarks: grid around center of face
        face_points = []
        for j in range(NUM_FACE_LANDMARKS):
            row = j // 22
            col = j % 22
            x = 0.35 + col * 0.014 + rng.normal(0, 0.005)
            y = 0.15 + row * 0.014 + rng.normal(0, 0.005)
            z = rng.normal(0, 0.01)
            face_points.append(make_point(x, y, z))

        frames.append({
            "timestamp": timestamp,
            "hand_landmarks": hand_points,
            "pose_landmarks": pose_points,
            "face_landmarks": face_points,
            "confidence_scores": {"hand": 0.95, "pose": 0.98, "face": 0.92},
            "is_valid": True,
        })

    return {
        "id": f"{sign_label}_{seq_id}_{int(t0)}",
        "label": sign_label,
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic ISL training data")
    parser.add_argument('--output', type=str, default='data/synthetic',
                        help='Output directory')
    parser.add_argument('--samples', type=int, default=50,
                        help='Samples per sign')
    parser.add_argument('--signs', type=str, nargs='*', default=None,
                        help='Specific signs to generate (default: all)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    signs = args.signs if args.signs else SIGNS

    total = 0
    for sign in signs:
        sign_dir = os.path.join(args.output, sign)
        os.makedirs(sign_dir, exist_ok=True)

        for i in range(args.samples):
            seq = generate_sequence(sign, i, rng)
            filepath = os.path.join(sign_dir, f"{seq['id']}.json")
            with open(filepath, 'w') as f:
                json.dump(seq, f)
            total += 1

        print(f"Generated {args.samples} samples for '{sign}'")

    print(f"\nTotal: {total} sequences saved to {args.output}")
    print(f"Signs: {len(signs)}")
    print(f"\nNext step: train the model with:")
    print(f"  python -m src.training.train_model --dataset {args.output} --vocab-size {len(signs)} --epochs 50")


if __name__ == '__main__':
    main()
