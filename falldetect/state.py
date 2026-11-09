from collections import deque
from dataclasses import dataclass, field
import time
import numpy as np

@dataclass
class PersonState:
    state: str = "STANDING"
    confidence: float = 0.0
    fall_streak: int = 0
    recovery_streak: int = 0
    last_alert: float = 0.0
    history: deque = field(default_factory=lambda: deque(maxlen=60))
    last_seen: float = field(default_factory=time.time)

class FallStateMachine:
    def __init__(self, config, fps=25.0):
        self.cfg = config
        self.fps = max(1.0, fps)
        self.people = {}

    def update(self, track_id, features, timestamp=None):
        now = timestamp if timestamp is not None else time.time()
        p = self.people.setdefault(int(track_id), PersonState())
        p.last_seen = now
        p.history.append((now, features))

        aspect = features["height_width_ratio"]
        angle = features["torso_angle"]
        visibility = features["keypoint_visibility"]

        # Short-term vertical displacement: positive means the person moved down.
        recent = list(p.history)
        drop = 0.0
        if len(recent) >= 2:
            old_t, old_f = recent[0]
            new_t, new_f = recent[-1]
            if new_t - old_t <= self.cfg.history_seconds and new_t > old_t:
                drop = new_f["normalized_center_y"] - old_f["normalized_center_y"]

        horizontal_body = aspect < self.cfg.lying_height_width_ratio
        torso_horizontal = angle is not None and angle > 55
        low_body = aspect < self.cfg.standing_height_ratio
        sudden_drop = drop > self.cfg.sudden_drop_ratio

        # Weighted explainable heuristic score.
        score = 0.0
        score += 0.42 if horizontal_body else 0.0
        score += 0.28 if torso_horizontal else 0.0
        score += 0.20 if sudden_drop else 0.0
        score += 0.10 if low_body else 0.0
        if visibility < 0.20:
            score *= 0.75
        score = min(1.0, score)
        p.confidence = score

        candidate = score >= self.cfg.fall_score_threshold
        if candidate:
            p.fall_streak += 1
            p.recovery_streak = 0
        else:
            p.recovery_streak += 1
            p.fall_streak = max(0, p.fall_streak - 1)

        event = None
        if p.state != "FALLEN" and p.fall_streak >= self.cfg.fallen_confirm_frames:
            p.state = "FALLEN"
            if now - p.last_alert >= self.cfg.alert_cooldown_seconds:
                event = "FALL_DETECTED"
                p.last_alert = now
        elif p.state == "FALLEN" and p.recovery_streak >= self.cfg.recovery_confirm_frames:
            p.state = "STANDING"
            p.fall_streak = 0
            event = "RECOVERED"

        return p.state, score, event, drop

    def prune(self, max_age=5.0):
        now = time.time()
        self.people = {k:v for k,v in self.people.items() if now-v.last_seen < max_age}
