# mediapipe_utils.py
import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=5, refine_landmarks=True)

def get_face_landmarks(frame):
    """Returns list of face landmarks for each detected face"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if results.multi_face_landmarks:
        return results.multi_face_landmarks
    return []

def calculate_ear(landmarks, image_w, image_h):
    """Compute Eye Aspect Ratio (EAR) for blink detection"""
    left_eye = [33, 159, 158, 133, 153, 144]
    right_eye = [362, 385, 387, 263, 373, 380]

    def eye_aspect_ratio(indices):
        p1 = np.array([landmarks.landmark[indices[0]].x * image_w, landmarks.landmark[indices[0]].y * image_h])
        p4 = np.array([landmarks.landmark[indices[3]].x * image_w, landmarks.landmark[indices[3]].y * image_h])
        p2 = np.array([landmarks.landmark[indices[1]].x * image_w, landmarks.landmark[indices[1]].y * image_h])
        p5 = np.array([landmarks.landmark[indices[4]].x * image_w, landmarks.landmark[indices[4]].y * image_h])
        p3 = np.array([landmarks.landmark[indices[2]].x * image_w, landmarks.landmark[indices[2]].y * image_h])
        p6 = np.array([landmarks.landmark[indices[5]].x * image_w, landmarks.landmark[indices[5]].y * image_h])

        ear = (np.linalg.norm(p2 - p5) + np.linalg.norm(p3 - p6)) / (2 * np.linalg.norm(p1 - p4))
        return ear

    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)
    return (left_ear + right_ear) / 2

def estimate_head_pose(landmarks, image_w, image_h):
    """Estimate yaw and pitch using a simplified approach"""
    nose_tip = landmarks.landmark[1]
    chin = landmarks.landmark[152]
    left_eye_corner = landmarks.landmark[33]
    right_eye_corner = landmarks.landmark[263]

    nose = np.array([nose_tip.x * image_w, nose_tip.y * image_h])
    chin_pt = np.array([chin.x * image_w, chin.y * image_h])
    left_eye_pt = np.array([left_eye_corner.x * image_w, left_eye_corner.y * image_h])
    right_eye_pt = np.array([right_eye_corner.x * image_w, right_eye_corner.y * image_h])

    yaw = np.degrees(np.arctan2(right_eye_pt[0] - left_eye_pt[0], right_eye_pt[1] - left_eye_pt[1]))
    pitch = np.degrees(np.arctan2(chin_pt[1] - nose[1], chin_pt[0] - nose[0]))
    return yaw, pitch
