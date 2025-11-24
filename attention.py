# attention_logic.py
from config import EAR_THRESHOLD, YAW_THRESHOLD, PITCH_THRESHOLD

def evaluate_attention(ear, yaw, pitch):
    """Combine EAR and head pose to decide attention"""
    score = 0
    if ear > EAR_THRESHOLD: score += 1
    if abs(yaw) < YAW_THRESHOLD: score += 1
    if abs(pitch) < PITCH_THRESHOLD: score += 1
    return "Attentive" if score >= 2 else "Distracted"
