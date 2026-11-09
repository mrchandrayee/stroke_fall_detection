import csv
from pathlib import Path
from datetime import datetime

class EventLogger:
    def __init__(self, path="runs/fall_events.csv"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if self.path.stat().st_size == 0:
            self.writer.writerow(["timestamp", "track_id", "event", "score", "drop_ratio"])
            self.file.flush()

    def log(self, track_id, event, score, drop):
        self.writer.writerow([datetime.now().isoformat(timespec="seconds"),
                              track_id, event, f"{score:.3f}", f"{drop:.4f}"])
        self.file.flush()
        print(f"[ALERT] person={track_id} event={event} score={score:.2f}")

    def close(self):
        self.file.close()
