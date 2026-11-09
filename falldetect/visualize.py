import cv2
import numpy as np

SKELETON = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),
            (11,12),(11,13),(13,15),(12,14),(14,16)]

def draw_pose(frame, keypoints, threshold=0.20):
    kp = np.asarray(keypoints)
    for a,b in SKELETON:
        if kp[a,2] >= threshold and kp[b,2] >= threshold:
            pa = tuple(kp[a,:2].astype(int)); pb = tuple(kp[b,:2].astype(int))
            cv2.line(frame, pa, pb, (0, 220, 255), 2, cv2.LINE_AA)
    for x,y,c in kp:
        if c >= threshold:
            cv2.circle(frame, (int(x),int(y)), 3, (40,255,80), -1)

def annotate(frame, detections, total_falls):
    h,w = frame.shape[:2]
    panel = frame.copy()
    cv2.rectangle(panel, (0,0), (w,58), (12,20,28), -1)
    cv2.addWeighted(panel, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, "AI FALL DETECTION", (14,23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60,240,100), 2)
    cv2.putText(frame, f"ACTIVE FALL ALERTS: {total_falls}", (14,46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70,120,255), 1)
    for box, track_id, state, score, keypoints in detections:
        x1,y1,x2,y2 = map(int,box)
        color = (40,40,245) if state == "FALLEN" else (50,220,70)
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
        label = f"ID {track_id} | {state} | {score*100:.0f}%"
        cv2.putText(frame,label,(x1,max(70,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,color,2,cv2.LINE_AA)
        draw_pose(frame,keypoints)
    return frame
