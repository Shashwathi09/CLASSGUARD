import cv2
import numpy as np
import torch
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import mediapipe as mp

# --------------- Setup ---------------

# 1️⃣ YOLOv5 for detecting people
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', trust_repo=True)
model.classes = [0]  # class 0 = person

# 2️⃣ MediaPipe Face Mesh
mp_face = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=10)
LEFT = [362, 385, 387, 263, 373, 380]
RIGHT = [33, 160, 158, 133, 153, 144]

def compute_ear(landmarks, eye_idxs):
    p = [landmarks[i] for i in eye_idxs]
    A = np.hypot(p[1][0]-p[5][0], p[1][1]-p[5][1])
    B = np.hypot(p[2][0]-p[4][0], p[2][1]-p[4][1])
    C = np.hypot(p[0][0]-p[3][0], p[0][1]-p[3][1])
    return (A + B) / (2 * C)

# 3D Model points for head pose
model_points = np.array([
    (0.0, 0.0, 0.0),           # Nose tip
    (0.0, -330.0, -65.0),      # Chin
    (-225.0, 170.0, -135.0),   # Left eye left corner
    (225.0, 170.0, -135.0),    # Right eye right corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    (150.0, -150.0, -125.0)    # Right mouth corner
], dtype=np.float64)

# 3️⃣ GUI setup
root = tk.Tk()
root.title("Classroom Attention Monitor")

# 👇 Maximize Tkinter window (not fullscreen)
fig = Figure(figsize=(4, 2))
ax = fig.add_subplot(111)
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

# 4️⃣ Video source: MP4 file
cap = cv2.VideoCapture("classroom.mp4")

# 5️⃣ Save output video
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, 20.0,
                      (int(cap.get(3)), int(cap.get(4))))

# 👇 Maximize OpenCV window (not fullscreen)
cv2.namedWindow('Classroom Feed', cv2.WINDOW_NORMAL)

# ------------ Frame Processing Loop ------------

def update_frame():
    ret, frame = cap.read()
    if not ret:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        root.destroy()
        return

    people = model(frame).xyxy[0].cpu().numpy()
    attentive = distracted = 0

    for *xy, conf, cls in people:
        x1, y1, x2, y2 = map(int, xy)
        roi = frame[y1:y2, x1:x2]
        img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        res = mp_face.process(img)

        if res.multi_face_landmarks:
            for face_landmarks in res.multi_face_landmarks:
                h, w = roi.shape[:2]
                pts = [(int(p.x * w), int(p.y * h)) for p in face_landmarks.landmark]

                # Bounding box
                x_coords = [p[0] for p in pts]
                y_coords = [p[1] for p in pts]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                cv2.rectangle(roi, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

                # EAR and attention
                ear = (compute_ear(pts, LEFT) + compute_ear(pts, RIGHT)) / 2
                label = "Attentive" if ear > 0.25 else "Distracted"
                color = (0, 255, 0) if label == "Attentive" else (0, 0, 255)
                cv2.putText(roi, label, (x_min, y_min - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                # Count
                if label == "Attentive":
                    attentive += 1
                else:
                    distracted += 1

                # Gaze direction
                def get_eye_center(eye_pts):
                    x = sum([p[0] for p in eye_pts]) // len(eye_pts)
                    y = sum([p[1] for p in eye_pts]) // len(eye_pts)
                    return (x, y)

                left_eye_pts = [pts[i] for i in LEFT]
                right_eye_pts = [pts[i] for i in RIGHT]
                left_center = get_eye_center(left_eye_pts)
                right_center = get_eye_center(right_eye_pts)

                cv2.circle(roi, left_center, 2, (255, 255, 255), -1)
                cv2.circle(roi, right_center, 2, (255, 255, 255), -1)

                # Head Pose
                try:
                    image_points = np.array([
                        pts[1],   # Nose tip
                        pts[152], # Chin
                        pts[263], # Left eye
                        pts[33],  # Right eye
                        pts[287], # Left mouth
                        pts[57],  # Right mouth
                    ], dtype=np.float64)

                    focal_length = w
                    center = (w / 2, h / 2)
                    camera_matrix = np.array([
                        [focal_length, 0, center[0]],
                        [0, focal_length, center[1]],
                        [0, 0, 1]
                    ], dtype=np.float64)

                    dist_coeffs = np.zeros((4, 1))
                    success, rvec, tvec = cv2.solvePnP(model_points, image_points,
                                                       camera_matrix, dist_coeffs)
                    nose_end_point2D, _ = cv2.projectPoints(
                        np.array([(0.0, 0.0, 1000.0)]),
                        rvec, tvec, camera_matrix, dist_coeffs)
                    p1 = tuple(image_points[0].astype(int))
                    p2 = tuple(nose_end_point2D[0][0].astype(int))
                    cv2.line(roi, p1, p2, (255, 255, 255), 2)

                    # Direction Text
                    x_diff = p2[0] - p1[0]
                    y_diff = p2[1] - p1[1]
                    direction = ""
                    if abs(x_diff) > abs(y_diff):
                        direction = "Looking Right" if x_diff > 20 else "Looking Left"
                    else:
                        direction = "Looking Down" if y_diff > 20 else "Looking Up"

                    cv2.putText(roi, direction, (x_min, y_max + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)
                except:
                    pass

    # Attention percentages
    total = attentive + distracted
    per_att = (attentive / total * 100) if total else 0
    per_dis = 100 - per_att

    # Update bar chart
    ax.clear()
    ax.bar(['Attentive', 'Distracted'], [per_att, per_dis],
           color=['green', 'red'])
    ax.set_ylim(0, 100)
    ax.set_ylabel('% of Students')
    ax.set_title('Attention Levels')
    canvas.draw()

    # Show and save video
    cv2.imshow('Classroom Feed', frame)
    out.write(frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        root.destroy()
        return

    root.after(30, update_frame)

# Start the GUI loop
root.after(0, update_frame)
root.mainloop()
