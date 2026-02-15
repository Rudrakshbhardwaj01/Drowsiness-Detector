import numpy as np

# MediaPipe eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def euclidean(p1, p2):
    return np.linalg.norm(p1 - p2)

def compute_ear(landmarks, eye_indices, frame_w, frame_h):
    points = []

    for idx in eye_indices:
        lm = landmarks.landmark[idx]
        x = lm.x * frame_w
        y = lm.y * frame_h
        points.append(np.array([x, y]))

    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = euclidean(p2, p6)
    vertical_2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear
