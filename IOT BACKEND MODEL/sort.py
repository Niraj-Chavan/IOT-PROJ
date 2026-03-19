# import cv2
# import numpy as np
# import tensorflow as tf
# import mediapipe as mp
# import time
# import winsound  # For buzzer sound (Windows only)
#
# # Load your pre-trained ResNet50V2 model
# MODEL_PATH = "C:/model/resnet50v2_model.keras"  # Update with your model path
# model = tf.keras.models.load_model(MODEL_PATH)
#
# # Initialize MediaPipe Face Mesh
# mp_face_mesh = mp.solutions.face_mesh
# face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)
#
# # Define mouth and eye landmarks
# MOUTH_LANDMARKS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]
# LEFT_EYE = [33, 160, 158, 133, 153, 144]
# RIGHT_EYE = [362, 385, 387, 263, 373, 380]
#
# # Constants
# EYETHRESHOLD = 0.24  # Eye aspect ratio threshold
# EYE_CLOSED_DURATION = 2  # Seconds for eye closure to trigger buzzer
# yawning_duration = 3  # Seconds to trigger buzzer for yawning
#
# # Buzzer tracking
# buzzer_times = []  # Stores timestamps of buzzer activations
# BUZZER_THRESHOLD = 3  # Number of buzzers before alert
# BUZZER_TIME_WINDOW = 20  # Time window in seconds
#
# def extract_mouth(frame, landmarks, w, h):
#     points = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH_LANDMARKS])
#     x_min, y_min = np.min(points, axis=0)
#     x_max, y_max = np.max(points, axis=0)
#     margin = 10
#     x_min, y_min = max(0, x_min - margin), max(0, y_min - margin)
#     x_max, y_max = min(w, x_max + margin), min(h, y_max + margin)
#     mouth_img = frame[y_min:y_max, x_min:x_max]
#     if mouth_img.size == 0:
#         return None
#     mouth_img = cv2.resize(mouth_img, (224, 224)) / 255.0
#     return np.expand_dims(mouth_img, axis=0)
#
# def eye_aspect_ratio(eye):
#     A = np.linalg.norm(eye[1] - eye[5])
#     B = np.linalg.norm(eye[2] - eye[4])
#     C = np.linalg.norm(eye[0] - eye[3])
#     return (A + B) / (2.0 * C)
#
# cap = cv2.VideoCapture(0)
# yawning_start_time = None
# eye_start_time = None
#
# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break
#     h, w, _ = frame.shape
#     rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     results = face_mesh.process(rgb_frame)
#
#     if results.multi_face_landmarks:
#         for face_landmarks in results.multi_face_landmarks:
#             mouth_img = extract_mouth(frame, face_landmarks.landmark, w, h)
#             if mouth_img is not None and model.predict(mouth_img)[0][0] > 0.5:
#                 if yawning_start_time is None:
#                     yawning_start_time = time.time()
#                 if time.time() - yawning_start_time >= yawning_duration:
#                     winsound.Beep(1000, 1000)
#                     buzzer_times.append(time.time())
#                     yawning_start_time = None
#             else:
#                 yawning_start_time = None
#
#             left_eye = np.array([(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in LEFT_EYE])
#             right_eye = np.array([(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in RIGHT_EYE])
#             avg_ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
#
#             if avg_ear < EYETHRESHOLD:
#                 if eye_start_time is None:
#                     eye_start_time = time.time()
#                 if time.time() - eye_start_time >= EYE_CLOSED_DURATION:
#                     winsound.Beep(1000, 1000)
#                     buzzer_times.append(time.time())
#                     eye_start_time = None
#             else:
#                 eye_start_time = None
#
    # buzzer_times = [t for t in buzzer_times if time.time() - t <= BUZZER_TIME_WINDOW]
    # if len(buzzer_times) >= BUZZER_THRESHOLD:
    #     print("ALERT: Driver is very drowsy! Immediate rest needed.")
    #     buzzer_times = []
#
#     cv2.imshow("Drowsy Detection", frame)
#     if cv2.waitKey(1) & 0xFF == ord('f'):
#         break
#
# cap.release()
# cv2.destroyAllWindows()


"caliba"

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import time
import winsound  # For buzzer sound (Windows only)

# Load your pre-trained ResNet50V2 model
MODEL_PATH = "C:/model/resnet50v2_model.keras"  # Update with your model path
model = tf.keras.models.load_model(MODEL_PATH)

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Define mouth and eye landmarks (MediaPipe's 468 landmarks)
MOUTH_LANDMARKS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Function to extract mouth region as an image
def extract_mouth(frame, landmarks, w, h):
    points = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH_LANDMARKS])
    x_min, y_min = np.min(points, axis=0)
    x_max, y_max = np.max(points, axis=0)
    margin = 10  # Add some margin
    x_min, y_min = max(0, x_min - margin), max(0, y_min - margin)
    x_max, y_max = min(w, x_max + margin), min(h, y_max + margin)
    mouth_img = frame[y_min:y_max, x_min:x_max]
    if mouth_img.size == 0:
        return None
    mouth_img = cv2.resize(mouth_img, (224, 224)) / 255.0
    return np.expand_dims(mouth_img, axis=0)

# Eye aspect ratio function
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

# Open webcam
cap = cv2.VideoCapture(0)

# Calibration Phase
print("Please close your eyes lightly for calibration...")
ear_values = []
calibration_duration = 5  # seconds
start_time = time.time()
while time.time() - start_time < calibration_duration:
    ret, frame = cap.read()
    if not ret:
        break
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            left_eye = np.array([(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in LEFT_EYE])
            right_eye = np.array([(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in RIGHT_EYE])
            ear_values.append((eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0)
print("Calibration complete!")
EYETHRESHOLD = np.mean(ear_values)+0.06  # Set threshold dynamically
print(f"Updated Eye Threshold: {EYETHRESHOLD:.2f}")

# Detection Phase
# Buzzer tracking
buzzer_times = []  # Stores timestamps of buzzer activations
BUZZER_THRESHOLD = 3  # Number of buzzers before alert
BUZZER_TIME_WINDOW = 20  # Time window in seconds

yawning_start_time = None
eye_start_time = None
yawning_duration = 3  # Seconds to trigger buzzer for yawning
EYE_CLOSED_DURATION = 2  # Seconds for eye closure to trigger buzzer
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mouth_img = extract_mouth(frame, face_landmarks.landmark, w, h)
            if mouth_img is not None:
                if model.predict(mouth_img)[0][0] > 0.5:
                    if yawning_start_time is None:
                        yawning_start_time = time.time()
                    if time.time() - yawning_start_time >= yawning_duration:
                        winsound.Beep(1000, 1000)
                        cv2.putText(frame, "Drowsy", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                        yawning_start_time = None
                else:
                    yawning_start_time = None
            left_eye = np.array([(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in LEFT_EYE])
            right_eye = np.array([(int(face_landmarks.landmark[i].x * w), int(face_landmarks.landmark[i].y * h)) for i in RIGHT_EYE])
            avg_ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
            if avg_ear < EYETHRESHOLD:
                if eye_start_time is None:
                    eye_start_time = time.time()
                if time.time() - eye_start_time >= EYE_CLOSED_DURATION:
                    winsound.Beep(1000, 1000)
                    cv2.putText(frame, "Drowsy", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    eye_start_time = None
            else:
                eye_start_time = None

    buzzer_times = [t for t in buzzer_times if time.time() - t <= BUZZER_TIME_WINDOW]
    if len(buzzer_times) >= BUZZER_THRESHOLD:
        print("ALERT: Driver is very drowsy! Immediate rest needed.")
        buzzer_times = []

    cv2.imshow("Drowsy Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('f'):
        break
cap.release()
cv2.destroyAllWindows()


