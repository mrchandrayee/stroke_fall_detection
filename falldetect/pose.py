import numpy as np

# COCO keypoint indices used by YOLO pose models
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

def _midpoint(a, b):
    return (a + b) / 2.0

def extract_features(keypoints, box, frame_height, frame_width):
    """
    keypoints: (17,3) x/y/confidence; box: x1,y1,x2,y2.
    Returns normalized pose measurements. Values are heuristics, not clinical metrics.
    """
    kp = np.asarray(keypoints, dtype=float)
    x1, y1, x2, y2 = map(float, box)
    bw, bh = max(1.0, x2-x1), max(1.0, y2-y1)
    valid = kp[:, 2] >= 0.20

    def point(i):
        return kp[i, :2] if valid[i] else np.array([np.nan, np.nan])

    shoulders = [point(L_SHOULDER), point(R_SHOULDER)]
    hips = [point(L_HIP), point(R_HIP)]
    ankles = [point(L_ANKLE), point(R_ANKLE)]
    shoulders = [p for p in shoulders if np.isfinite(p).all()]
    hips = [p for p in hips if np.isfinite(p).all()]
    ankles = [p for p in ankles if np.isfinite(p).all()]

    torso_angle = None
    if shoulders and hips:
        s = np.mean(shoulders, axis=0)
        h = np.mean(hips, axis=0)
        dx, dy = h[0]-s[0], h[1]-s[1]
        # 0° = upright vertical torso; 90° = horizontal torso
        torso_angle = float(abs(np.degrees(np.arctan2(dx, max(1e-6, dy)))))

    shoulder_y = float(np.mean([p[1] for p in shoulders])) if shoulders else None
    hip_y = float(np.mean([p[1] for p in hips])) if hips else None
    ankle_y = float(np.mean([p[1] for p in ankles])) if ankles else None

    return {
        "bbox_width": bw,
        "bbox_height": bh,
        "height_width_ratio": bh / bw,
        "center_x": (x1+x2)/2,
        "center_y": (y1+y2)/2,
        "normalized_center_y": ((y1+y2)/2) / max(1, frame_height),
        "torso_angle": torso_angle,
        "shoulder_y": shoulder_y,
        "hip_y": hip_y,
        "ankle_y": ankle_y,
        "keypoint_visibility": float(np.mean(valid)),
    }
