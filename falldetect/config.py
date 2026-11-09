from dataclasses import dataclass

@dataclass
class Config:
    model: str = "yolov8n-pose.pt"
    confidence: float = 0.35
    image_size: int = 960
    tracker: str = "bytetrack.yaml"
    fall_score_threshold: float = 0.68
    fallen_confirm_frames: int = 5
    recovery_confirm_frames: int = 12
    standing_height_ratio: float = 0.72
    lying_height_width_ratio: float = 0.78
    sudden_drop_ratio: float = 0.22
    history_seconds: float = 2.0
    alert_cooldown_seconds: float = 10.0
