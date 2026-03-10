import time
import math
import cv2
import mediapipe as mp

from pathlib import Path

# win
# import pydirectinput

# mac
import pyautogui

# MediaPipe setup 
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = Path(__file__).parent / "face_landmarker.task"

CAMERA_INDEX = 2

# Blink tuning 
EAR_THRESHOLD = 0.5         # lower = less sensitive
MIN_CLOSED_FRAMES = 2       # eye must be closed this many frames
BLINK_COOLDOWN = 0.2        # 'cooldown' between blinks

# Eye landmarks
LEFT_EYE_IDS = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDS = [362, 385, 387, 263, 373, 380]

closed_frames = 0
eyes_currently_closed = False
last_blink_time = 0


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


# 
# Simple EAR (Eye Aspect Ratio):
# vertical distances / horizontal distance
# eye_points = [left_corner, top1, top2, right_corner, bottom1, bottom2]
# 
def eye_aspect_ratio(landmarks, eye_points):

    p1 = landmarks[eye_points[0]]
    p2 = landmarks[eye_points[1]]
    p3 = landmarks[eye_points[2]]
    p4 = landmarks[eye_points[3]]
    p5 = landmarks[eye_points[4]]
    p6 = landmarks[eye_points[5]]

    vertical_1 = distance(p2, p5)
    vertical_2 = distance(p3, p6)
    horizontal = distance(p1, p4)

    if horizontal == 0:
        return 0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def detect_blink(landmarks):
    global closed_frames, eyes_currently_closed, last_blink_time
  
    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE_IDS)
    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE_IDS)
    ear = (left_ear + right_ear) / 2.0

    now = time.time()
    blinked = False

    if ear < EAR_THRESHOLD:
        closed_frames += 1
        if closed_frames >= MIN_CLOSED_FRAMES:
            eyes_currently_closed = True
    else:
        if eyes_currently_closed and (now - last_blink_time) > BLINK_COOLDOWN:
            blinked = True
            last_blink_time = now

        closed_frames = 0
        eyes_currently_closed = False

    return blinked, ear

def draw_eye_points(frame, landmarks, eye_ids):
    h, w, _ = frame.shape
    points = []

    for idx in eye_ids:
        point = landmarks[idx]
        x = int(point.x * w)
        y = int(point.y * h)
        points.append((x, y))

        cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)

    connections = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 4), (4, 0)]
    for a, b in connections:
        cv2.line(frame, points[a], points[b], (0, 125, 255), 1)

def create_camera_capture():
    # Mac
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print("Could not open webcam.")
        return
    
    return cap

def main():
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1
    )

    with FaceLandmarker.create_from_options(options) as landmarker:

        cap = create_camera_capture()
        if cap is None:
            return

        print("Press Q to quit.")

        # loop for every frame
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            status_text = "No face"

            # if face is detected
            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                blinked, ear = detect_blink(landmarks)
                status_text = f"EAR: {ear:.3f}"

                
                draw_eye_points(frame, landmarks, LEFT_EYE_IDS)
                draw_eye_points(frame, landmarks, RIGHT_EYE_IDS)

                if blinked:
                    print("BLINK!")
                    on_blink()

                    cv2.putText(
                        frame,
                        "BLINK!",
                        (400, 350),
                        cv2.FONT_HERSHEY_DUPLEX,
                        5,
                        (0, 0, 255),
                        15,
                    )

            cv2.putText(
                frame,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Blink Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

# 
# Trigger configured action when a blink is detected
# 
def on_blink():
    pyautogui.click()
    return



if __name__ == "__main__":
    main()