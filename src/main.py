import cv2

from config import CAMERA_INDEX, WINDOW_NAME, EXIT_KEY
from detection.faceDetector import FaceMeshDetector
from features.eyeFeatures import compute_ear, LEFT_EYE, RIGHT_EYE


# -------------------------
# Drowsiness parameters
# -------------------------
EAR_THRESHOLD = 0.23        # eye considered closed
CONSEC_FRAMES = 20          # frames eyes must stay closed (~0.7 sec @30fps)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    detector = FaceMeshDetector()

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    eye_closed_frames = 0
    state = "ALERT"

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame")
            break

        landmarks = detector.detect(frame)

        if landmarks:
            h, w, _ = frame.shape

            # ---- EAR computation ----
            left_ear = compute_ear(landmarks, LEFT_EYE, w, h)
            right_ear = compute_ear(landmarks, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0

            # ---- Eye closure logic (temporal) ----
            if ear < EAR_THRESHOLD:
                eye_closed_frames += 1
            else:
                eye_closed_frames = 0

            if eye_closed_frames >= CONSEC_FRAMES:
                state = "DROWSY"
            else:
                state = "ALERT"

            # ---- Draw eye landmarks ----
            for idx in LEFT_EYE + RIGHT_EYE:
                lm = landmarks.landmark[idx]
                x = int(lm.x * w)
                y = int(lm.y * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # ---- Display EAR ----
            cv2.putText(
                frame,
                f"EAR: {ear:.3f}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # ---- Display state ----
            color = (0, 0, 255) if state == "DROWSY" else (0, 255, 0)
            cv2.putText(
                frame,
                f"STATE: {state}",
                (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == EXIT_KEY:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
