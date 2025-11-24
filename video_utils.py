# video_utils.py
import cv2

def draw_face_box(frame, bbox, label):
    """Draw face bounding box and label"""
    x1, y1, x2, y2 = bbox
    color = (0, 255, 0) if label == "Attentive" else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame
