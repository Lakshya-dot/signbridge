"""
SignBridge Canonical Sign Generator & Dataset Synthesizer (v4.0)
Generates anatomically realistic 3D MediaPipe hand & pose configurations across
36 Indian Sign Language (ISL) classes covering:
- Basic Conversation (I, YOU, YES, NO, WHAT, WHERE, WHEN, WHY, HOW, NAME, NICE, MEET, GOOD, BAD, HAPPY, PLEASE, THANK YOU, TODAY, TOMORROW, STOP)
- Hospital & Emergency (HELP, HOSPITAL, DOCTOR, EMERGENCY, SICK, FEVER, PAIN, TIRED, MEDICINE)
- Public Places & Daily Needs (POLICE, BUS, WATER, FOOD, WANT, NEED)
Includes realistic curved finger flexion for curled fingers so trained ML models
generalize smoothly to live human webcam landmarks.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any
from .feature_engine import FeatureEngine

SIGNS_LIST = [
    "IDLE",        # Hands relaxed or away from camera
    "I",           # Pointing inward to chest (unimanual)
    "YOU",         # Pointing forward at camera (unimanual)
    "YES",         # Upright nodding fist near shoulder/chin (unimanual)
    "NO",          # Index + middle tapping thumb tip (unimanual pinch)
    "NAME",        # Tapping index and middle fingers together (bimanual)
    "HOW",         # Curved hands rolling upward/forward (bimanual)
    "PLEASE",      # Open flat palm centered on chest (unimanual)
    "THANK YOU",   # Flat hand from chin moving forward (unimanual)
    "MEET",        # Index fingers upright touching knuckles (bimanual)
    "NICE",        # Right palm sliding over flat left palm (bimanual)
    "WHAT",        # Open palm facing UP (unimanual)
    "WHERE",       # Both open palms facing UP side-by-side (bimanual)
    "WHEN",        # Index fingers touching horizontally (bimanual)
    "WHY",         # Y-hand (thumb + pinky) near temple/chest (unimanual)
    "HELP",        # Right fist on flat left palm (bimanual)
    "HOSPITAL",    # Index fingers crossing into '+' (bimanual)
    "DOCTOR",      # Two fingers checking pulse on left wrist (bimanual)
    "EMERGENCY",   # Both fists shaking rapidly near shoulders (bimanual)
    "POLICE",      # Right hand tapping left shoulder badge (unimanual cross-body)
    "BUS",         # Both fists holding steering wheel side-by-side (bimanual)
    "SICK",        # Hand near forehead/temple (unimanual)
    "FEVER",       # Back of hand resting on forehead (unimanual high)
    "PAIN",        # Index fingers pointing toward each other near chest (bimanual)
    "TIRED",       # Both open hands drooping down on chest (bimanual)
    "MEDICINE",    # Grinding right fist/thumb into flat left palm (bimanual)
    "FOOD",        # Pinched fingers tapping mouth (unimanual)
    "WATER",       # 3 middle fingers ('W') near chin (unimanual)
    "WANT",        # Clawed/curved hand pulling inward at lower chest (unimanual)
    "NEED",        # Hooked/bent index finger (unimanual)
    "GOOD",        # Thumbs-up at chest level (unimanual)
    "BAD",         # Thumbs-down at chest level (unimanual)
    "HAPPY",       # Both flat palms brushing upward on chest (bimanual)
    "TODAY",       # Both Y-hands or palms facing downward (bimanual)
    "TOMORROW",    # Thumb forward from cheek (unimanual)
    "STOP"         # Vertical open palm pushed upright facing forward (unimanual)
]


def _rotate_hand_3d(pts: np.ndarray, rx: float, ry: float, rz: float) -> np.ndarray:
    """Applies small 3D Euler rotation around the wrist origin for realistic augmentation."""
    origin = pts[0].copy()
    rel = pts - origin
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    R = Rz @ Ry @ Rx
    return (rel @ R.T) + origin


def generate_canonical_landmarks(sign_name: str) -> Dict[str, Any]:
    """Generates anatomically realistic raw MediaPipe holistic landmark dictionary."""
    data = {
        "has_left_hand": False,
        "has_right_hand": False,
        "has_pose": True,
        "left_hand": np.zeros((21, 3), dtype=np.float32),
        "right_hand": np.zeros((21, 3), dtype=np.float32),
        "pose_anchors": np.array([
            [0.5, 0.25, 0.0],   # Nose
            [0.35, 0.45, 0.0],  # Left shoulder
            [0.65, 0.45, 0.0]   # Right shoulder
        ], dtype=np.float32)
    }

    if sign_name == "IDLE":
        if np.random.rand() > 0.5:
            data["has_right_hand"] = True
            data["right_hand"][0] = [0.6, 0.88, 0.0]
        return data

    def build_hand(wrist_pos, finger_states, dir_mult=(0.0, -0.032, 0.0), thumb_dir=(-0.025, -0.025, -0.01)):
        hand = np.zeros((21, 3), dtype=np.float32)
        hand[0] = wrist_pos
        mcp_offsets = [
            [-0.035, -0.035, 0.0],  # Thumb CMC
            [-0.020, -0.080, 0.0],  # Index MCP
            [0.000, -0.088, 0.0],   # Middle MCP
            [0.020, -0.082, 0.0],   # Ring MCP
            [0.038, -0.068, 0.0]    # Pinky MCP
        ]
        chain_indices = [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
            [17, 18, 19, 20]
        ]
        for f_idx, (is_ext, offset, indices) in enumerate(zip(finger_states, mcp_offsets, chain_indices)):
            base_pt = wrist_pos + np.array(offset, dtype=np.float32)
            hand[indices[0]] = base_pt
            if is_ext:
                d = np.array(thumb_dir if f_idx == 0 else dir_mult, dtype=np.float32)
                for step_i, pt_idx in enumerate(indices[1:], start=1):
                    hand[pt_idx] = base_pt + d * step_i
            else:
                # Realistic 3-joint flexion curl into the palm (PIP out, DIP bend down, TIP tuck back)
                if f_idx == 0:
                    hand[indices[1]] = base_pt + np.array([0.015, -0.015, -0.010], dtype=np.float32)
                    hand[indices[2]] = hand[indices[1]] + np.array([0.020, 0.005, 0.005], dtype=np.float32)
                    hand[indices[3]] = hand[indices[2]] + np.array([0.015, 0.012, 0.010], dtype=np.float32)
                else:
                    hand[indices[1]] = base_pt + np.array([0.0, -0.015, -0.018], dtype=np.float32)
                    hand[indices[2]] = hand[indices[1]] + np.array([0.0, 0.018, 0.010], dtype=np.float32)
                    hand[indices[3]] = hand[indices[2]] + np.array([0.0, 0.022, 0.022], dtype=np.float32)
        return hand

    # --- 1. GREETINGS & BASIC CONVERSATION ---
    if sign_name == "I":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.52, 0.52, -0.02]), [False, True, False, False, False], (0.0, 0.015, 0.028))

    elif sign_name == "YOU":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.56, 0.45, -0.15]), [False, True, False, False, False], (0.0, -0.020, -0.035))

    elif sign_name == "YES":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.58, 0.36, -0.07]), [False, False, False, False, False])

    elif sign_name == "NO":
        data["has_right_hand"] = True
        # Pinching thumb + index + middle at tip
        h = build_hand(np.array([0.56, 0.42, -0.09]), [True, True, True, False, False], (0.0, -0.018, -0.026), (0.015, -0.025, -0.025))
        h[4] = (h[8] + h[12]) * 0.5 + np.array([0.0, 0.008, 0.0], dtype=np.float32)
        data["right_hand"] = h

    elif sign_name == "NAME":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.46, 0.48, -0.05]), [False, True, True, False, False])
        data["right_hand"] = build_hand(np.array([0.54, 0.48, -0.05]), [False, True, True, False, False])

    elif sign_name == "HOW":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.40, 0.52, -0.06]), [True, True, True, True, False], (0.0, -0.015, -0.025))
        data["right_hand"] = build_hand(np.array([0.60, 0.52, -0.06]), [True, True, True, True, False], (0.0, -0.015, -0.025))

    elif sign_name == "PLEASE":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.50, 0.48, -0.02]), [True, True, True, True, True], (0.0, -0.030, 0.0))

    elif sign_name == "THANK YOU":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.52, 0.34, -0.10]), [True, True, True, True, True], (0.0, -0.015, -0.030))

    elif sign_name == "MEET":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.46, 0.46, -0.06]), [False, True, False, False, False])
        data["right_hand"] = build_hand(np.array([0.54, 0.46, -0.06]), [False, True, False, False, False])

    elif sign_name == "NICE":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.46, 0.53, -0.05]), [True, True, True, True, True], (0.030, 0.0, -0.01))
        data["right_hand"] = build_hand(np.array([0.50, 0.49, -0.06]), [True, True, True, True, True], (-0.025, 0.0, -0.01))

    # --- 2. QUESTIONS ---
    elif sign_name == "WHAT":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.62, 0.52, -0.10]), [True, True, True, True, True], (0.012, -0.010, -0.025))

    elif sign_name == "WHERE":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.36, 0.50, -0.08]), [True, True, True, True, True], (0.0, -0.012, -0.028))
        data["right_hand"] = build_hand(np.array([0.64, 0.50, -0.08]), [True, True, True, True, True], (0.0, -0.012, -0.028))

    elif sign_name == "WHEN":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.42, 0.46, -0.06]), [False, True, False, False, False], (0.030, 0.0, 0.0))
        data["right_hand"] = build_hand(np.array([0.58, 0.46, -0.06]), [False, True, False, False, False], (-0.030, 0.0, 0.0))

    elif sign_name == "WHY":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.58, 0.30, -0.03]), [True, False, False, False, True])

    # --- 3. MEDICAL, EMERGENCY & PUBLIC PLACES ---
    elif sign_name == "HELP":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.47, 0.53, -0.08]), [True, True, True, True, True], (0.028, 0.0, -0.01))
        data["right_hand"] = build_hand(np.array([0.50, 0.47, -0.09]), [False, False, False, False, False])

    elif sign_name == "HOSPITAL":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.46, 0.46, -0.06]), [False, True, False, False, False], (0.0, -0.032, 0.0))
        data["right_hand"] = build_hand(np.array([0.54, 0.43, -0.07]), [False, True, False, False, False], (-0.032, 0.0, 0.0))

    elif sign_name == "DOCTOR":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.44, 0.54, -0.08]), [True, True, True, True, True])
        data["right_hand"] = build_hand(np.array([0.46, 0.50, -0.09]), [False, True, True, False, False], (-0.01, 0.02, 0.0))

    elif sign_name == "EMERGENCY":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.33, 0.38, -0.06]), [False, False, False, False, False])
        data["right_hand"] = build_hand(np.array([0.67, 0.38, -0.06]), [False, False, False, False, False])

    elif sign_name == "POLICE":
        # Tapping left shoulder badge with right flat hand
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.37, 0.41, -0.03]), [True, True, True, True, True], (-0.01, -0.025, 0.0))

    elif sign_name == "BUS":
        # Both fists holding steering wheel wide apart at chest level
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.36, 0.48, -0.09]), [False, False, False, False, False])
        data["right_hand"] = build_hand(np.array([0.64, 0.48, -0.09]), [False, False, False, False, False])

    elif sign_name == "SICK":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.57, 0.27, -0.02]), [False, True, True, False, False])

    elif sign_name == "FEVER":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.50, 0.23, -0.01]), [True, True, True, True, True], (-0.025, -0.01, 0.0))

    elif sign_name == "PAIN":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.43, 0.48, -0.05]), [False, True, False, False, False], (0.028, 0.0, 0.0))
        data["right_hand"] = build_hand(np.array([0.57, 0.48, -0.05]), [False, True, False, False, False], (-0.028, 0.0, 0.0))

    elif sign_name == "TIRED":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.41, 0.56, -0.04]), [True, True, True, True, True], (0.0, 0.022, 0.01))
        data["right_hand"] = build_hand(np.array([0.59, 0.56, -0.04]), [True, True, True, True, True], (0.0, 0.022, 0.01))

    elif sign_name == "MEDICINE":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.45, 0.53, -0.06]), [True, True, True, True, True], (0.025, 0.0, -0.01))
        data["right_hand"] = build_hand(np.array([0.49, 0.49, -0.07]), [True, False, False, False, False], (0.0, 0.0, 0.0), (0.0, 0.025, 0.0))

    # --- 4. DAILY REQUESTS & STATES ---
    elif sign_name == "FOOD":
        data["has_right_hand"] = True
        h = build_hand(np.array([0.52, 0.31, -0.03]), [True, True, True, True, True], (0.0, -0.015, 0.015))
        tip_center = np.array([0.52, 0.25, -0.01], dtype=np.float32)
        for tip_i in [4, 8, 12, 16, 20]:
            h[tip_i] = tip_center + np.random.uniform(-0.005, 0.005, 3).astype(np.float32)
        data["right_hand"] = h

    elif sign_name == "WATER":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.54, 0.34, -0.04]), [False, True, True, True, False])

    elif sign_name == "WANT":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.56, 0.52, -0.06]), [False, False, False, False, False])

    elif sign_name == "NEED":
        data["has_right_hand"] = True
        h = build_hand(np.array([0.56, 0.48, -0.05]), [False, True, False, False, False], (0.0, -0.02, -0.02))
        h[7] = h[6] + np.array([0.0, 0.015, -0.015], dtype=np.float32)
        h[8] = h[7] + np.array([0.0, 0.022, 0.005], dtype=np.float32)
        data["right_hand"] = h

    elif sign_name == "GOOD":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.56, 0.48, -0.08]), [True, False, False, False, False], thumb_dir=(0.0, -0.038, 0.0))

    elif sign_name == "BAD":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.56, 0.52, -0.08]), [True, False, False, False, False], thumb_dir=(0.0, 0.038, 0.0))

    elif sign_name == "HAPPY":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.42, 0.45, -0.04]), [True, True, True, True, True])
        data["right_hand"] = build_hand(np.array([0.58, 0.45, -0.04]), [True, True, True, True, True])

    elif sign_name == "TODAY":
        data["has_left_hand"] = True
        data["has_right_hand"] = True
        data["left_hand"] = build_hand(np.array([0.38, 0.55, -0.05]), [True, False, False, False, True])
        data["right_hand"] = build_hand(np.array([0.62, 0.55, -0.05]), [True, False, False, False, True])

    elif sign_name == "TOMORROW":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.58, 0.30, -0.04]), [True, False, False, False, False], thumb_dir=(0.0, -0.015, -0.030))

    elif sign_name == "STOP":
        data["has_right_hand"] = True
        data["right_hand"] = build_hand(np.array([0.58, 0.42, -0.14]), [True, True, True, True, True], (0.0, -0.038, 0.0))

    return data


def generate_augmented_dataset(samples_per_class: int = 180, output_path: str = "SignBridge/data/dataset.npz"):
    """
    Generates a full synthetic feature dataset across all 36 ISL signs with realistic spatial noise,
    3D hand rotations, and palm scaling invariance.
    """
    engine = FeatureEngine()
    X = []
    y = []

    print(f"Generating upgraded dataset for {len(SIGNS_LIST)} classes ({samples_per_class} samples each)...")

    for class_idx, sign_name in enumerate(SIGNS_LIST):
        for _ in range(samples_per_class):
            canonical = generate_canonical_landmarks(sign_name)
            sample = {
                "has_left_hand": canonical["has_left_hand"],
                "has_right_hand": canonical["has_right_hand"],
                "has_pose": canonical["has_pose"],
                "left_hand": canonical["left_hand"].copy(),
                "right_hand": canonical["right_hand"].copy(),
                "pose_anchors": canonical["pose_anchors"].copy()
            }

            noise_scale = 0.010
            rx, ry, rz = np.random.uniform(-0.18, 0.18, 3)

            if sample["has_left_hand"]:
                sample["left_hand"] = _rotate_hand_3d(sample["left_hand"], rx, ry, rz)
                sample["left_hand"] += np.random.normal(0, noise_scale, sample["left_hand"].shape)
                scale = np.random.uniform(0.85, 1.15)
                sample["left_hand"] = (sample["left_hand"] - sample["left_hand"][0]) * scale + sample["left_hand"][0]

            if sample["has_right_hand"]:
                sample["right_hand"] = _rotate_hand_3d(sample["right_hand"], rx, ry, rz)
                sample["right_hand"] += np.random.normal(0, noise_scale, sample["right_hand"].shape)
                scale = np.random.uniform(0.85, 1.15)
                sample["right_hand"] = (sample["right_hand"] - sample["right_hand"][0]) * scale + sample["right_hand"][0]

            if sample["has_pose"]:
                sample["pose_anchors"] += np.random.normal(0, 0.01, sample["pose_anchors"].shape)

            feat_vec = engine.extract_full_features(sample)
            X.append(feat_vec)
            y.append(class_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, X=X, y=y, classes=SIGNS_LIST)
    print(f"Dataset saved to {output_path}: {X.shape[0]} samples, {X.shape[1]} features.")
    return X, y, SIGNS_LIST


if __name__ == "__main__":
    generate_augmented_dataset()
