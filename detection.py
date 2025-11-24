# detection.py
import torch
from config import YOLO_MODEL_NAME

def load_yolo():
    """Load YOLOv5 model (GPU if available)"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = torch.hub.load('ultralytics/yolov5', YOLO_MODEL_NAME, pretrained=True)
    model.to(device)
    return model, device

def detect_faces(model, frame):
    """Detect faces and return list of bounding boxes"""
    results = model(frame)
    faces = []
    for *box, conf, cls in results.xyxy[0]:
        if conf >= 0.5:  # confidence filter
            x1, y1, x2, y2 = map(int, box)
            faces.append((x1, y1, x2, y2))
    return faces
