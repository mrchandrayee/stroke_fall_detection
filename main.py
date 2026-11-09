import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO
from falldetect.config import Config
from falldetect.pose import extract_features
from falldetect.state import FallStateMachine
from falldetect.alerts import EventLogger
from falldetect.visualize import annotate

def main():
    ap = argparse.ArgumentParser(description="CCTV person pose tracking and fall-event detection")
    ap.add_argument("--source", default="0", help="camera index, video file, or RTSP URL")
    ap.add_argument("--model", default="yolov8n-pose.pt")
    ap.add_argument("--output", default="runs/fall_annotated.mp4")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="", help='e.g. "0" for CUDA; empty for auto')
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--all-classes", action="store_true", help="Not recommended; default tracks persons only")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1: fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    cfg = Config(model=args.model, confidence=args.conf)
    model = YOLO(cfg.model)
    machine = FallStateMachine(cfg, fps=fps)
    logger = EventLogger()
    output = Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    writer = cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
    if not writer.isOpened():
        raise SystemExit(f"Cannot create output: {output}")

    frame_no = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            kwargs = dict(source=frame,persist=True,conf=cfg.confidence,
                          imgsz=cfg.image_size if hasattr(cfg,"image_size") else 960,
                          tracker=cfg.tracker,classes=None if args.all_classes else [0],
                          verbose=False)
            if args.device: kwargs["device"] = args.device
            result = model.track(**kwargs)[0]
            detections = []
            if result.boxes is not None and result.keypoints is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.cpu().numpy().astype(int)
                kps = result.keypoints.data.cpu().numpy()
                for box,tid,kp in zip(boxes,ids,kps):
                    feat = extract_features(kp,box,height,width)
                    state,score,event,drop = machine.update(tid,feat)
                    detections.append((box,tid,state,score,kp))
                    if event:
                        logger.log(tid,event,score,drop)
            machine.prune()
            fallen = sum(1 for p in machine.people.values() if p.state=="FALLEN")
            annotated = annotate(frame,detections,fallen)
            writer.write(annotated)
            frame_no += 1
            if not args.no_display:
                cv2.imshow("Fall Detection - press Q to quit",annotated)
                if cv2.waitKey(1)&0xFF == ord("q"): break
            if frame_no % 100 == 0:
                print(f"Processed {frame_no} frames")
    finally:
        cap.release(); writer.release(); logger.close(); cv2.destroyAllWindows()
    print(f"Annotated video: {output}")
    print("Event log: runs/fall_events.csv")

if __name__ == "__main__":
    main()
