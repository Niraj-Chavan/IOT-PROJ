from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import base64
import time
import os
from flask_cors import CORS

# ── Setup paths ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
CORS(app)

# ── Audio alerts (optional - won't crash if files missing) ───────────────────
BUZZER_AVAILABLE = False
try:
    import pygame
    pygame.mixer.init()
    BUZZER_SOUND_PATH = os.path.join(SCRIPT_DIR, 'buzzer.mp3')
    SECONDARY_SOUND_PATH = os.path.join(SCRIPT_DIR, 'secondary_buzzer.mp3')
    if os.path.exists(BUZZER_SOUND_PATH):
        BUZZER_AVAILABLE = True
        print("  ✓ Buzzer sound loaded")
    else:
        print(f"  ⚠ Buzzer sound not found at {BUZZER_SOUND_PATH}, using winsound fallback")
except Exception as e:
    print(f"  ⚠ Pygame not available: {e}, using winsound fallback")

def play_buzzer():
    if BUZZER_AVAILABLE:
        try:
            pygame.mixer.music.load(BUZZER_SOUND_PATH)
            pygame.mixer.music.play()
        except Exception:
            pass
    else:
        try:
            import winsound
            import threading
            threading.Thread(target=lambda: winsound.Beep(1000, 500), daemon=True).start()
        except Exception:
            pass

def play_secondary_buzzer():
    if BUZZER_AVAILABLE:
        try:
            pygame.mixer.music.load(SECONDARY_SOUND_PATH)
            pygame.mixer.music.play()
        except Exception:
            pass
    else:
        try:
            import winsound
            import threading
            threading.Thread(target=lambda: winsound.Beep(2000, 1000), daemon=True).start()
        except Exception:
            pass

# ── Load ML model ────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join(SCRIPT_DIR, 'resnet50v2_model.keras'))
model = None
model_loaded = False
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    model_loaded = True
    print(f"  ✓ Model loaded: {os.path.basename(MODEL_PATH)}")
except Exception as e:
    print(f"  ✗ Error loading model: {str(e)}")

# ── Initialize MediaPipe FaceLandmarker ──────────────────────────────────────
FACE_LANDMARKER_PATH = os.path.join(SCRIPT_DIR, 'face_landmarker.task')
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

face_landmarker_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_LANDMARKER_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)
face_landmarker = FaceLandmarker.create_from_options(face_landmarker_options)
print("  ✓ MediaPipe FaceLandmarker initialized")

# ── Landmark indices ─────────────────────────────────────────────────────────
MOUTH_LANDMARKS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ── Detection state ──────────────────────────────────────────────────────────
EYE_THRESHOLD = 0.25
EYES_CLOSED_START_TIME = None
YAWNING_START_TIME = None
EYES_CLOSED_DURATION = 1  # seconds
YAWNING_DURATION = 3  # seconds
drowsiness_timestamps = []


# ── Helper functions ─────────────────────────────────────────────────────────
def extract_mouth(frame, landmarks, w, h):
    points = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH_LANDMARKS])
    x_min, y_min = np.min(points, axis=0)
    x_max, y_max = np.max(points, axis=0)
    margin = 10
    x_min, y_min = max(0, x_min - margin), max(0, y_min - margin)
    x_max, y_max = min(w, x_max + margin), min(h, y_max + margin)
    mouth_img = frame[y_min:y_max, x_min:x_max]
    if mouth_img.size == 0:
        return None
    mouth_img = cv2.resize(mouth_img, (224, 224)) / 255.0
    return np.expand_dims(mouth_img, axis=0)


def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    if C == 0:
        return 0.0
    return float((A + B) / (2.0 * C))


def convert_to_native_types(obj):
    if isinstance(obj, dict):
        return {k: convert_to_native_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return convert_to_native_types(obj.tolist())
    else:
        return obj


def check_drowsiness_time_window():
    global drowsiness_timestamps
    current_time = time.time()
    drowsiness_timestamps = [t for t in drowsiness_timestamps if current_time - t <= 20]
    if len(drowsiness_timestamps) >= 5:
        play_secondary_buzzer()


def decode_frame(image_data):
    """Decode a base64 image data URL to an OpenCV frame."""
    encoded_data = image_data.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return frame


# ── Routes: Serve frontend files ─────────────────────────────────────────────
@app.route('/')
def home():
    return send_from_directory(SCRIPT_DIR, 'index.html')


@app.route('/script.js')
def serve_script():
    return send_from_directory(SCRIPT_DIR, 'script.js')


@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(SCRIPT_DIR, filename)


# ── Routes: API ──────────────────────────────────────────────────────────────
@app.route('/api/status')
def api_status():
    return jsonify({
        'status': 'API is running',
        'model_loaded': bool(model_loaded),
        'endpoints': {
            'calibrate': '/api/calibrate',
            'detect': '/api/detect'
        }
    })


@app.route('/api/calibrate', methods=['POST'])
def calibrate():
    global EYE_THRESHOLD
    ear_values = []

    if not request.json or 'frames' not in request.json:
        return jsonify({'error': 'No frames provided'}), 400

    frames = request.json['frames']
    for frame_data in frames:
        try:
            frame = decode_frame(frame_data)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = face_landmarker.detect(mp_image)

            if results.face_landmarks:
                for face_landmarks in results.face_landmarks:
                    left_eye = np.array(
                        [(int(face_landmarks[i].x * w), int(face_landmarks[i].y * h)) for i in LEFT_EYE])
                    right_eye = np.array(
                        [(int(face_landmarks[i].x * w), int(face_landmarks[i].y * h)) for i in RIGHT_EYE])
                    ear_values.append(float(
                        (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0))
        except Exception as e:
            print(f"Error processing calibration frame: {str(e)}")

    if len(ear_values) > 0:
        avg_ear = float(np.mean(ear_values))
        # Set threshold at 75% of the person's average open-eye EAR
        # When their EAR drops below this, eyes are considered closed
        EYE_THRESHOLD = float(avg_ear * 0.75)
        print(f"  ✓ Calibration: avg EAR = {avg_ear:.3f}, threshold set to {EYE_THRESHOLD:.3f}")
        return jsonify({
            'threshold': float(EYE_THRESHOLD),
            'avg_ear': avg_ear,
            'samples': len(ear_values)
        })
    else:
        return jsonify({'error': 'No face detected in calibration frames'}), 400


@app.route('/api/detect', methods=['POST'])
def detect_drowsiness():
    global EYES_CLOSED_START_TIME, YAWNING_START_TIME, EYE_THRESHOLD

    if not model_loaded:
        return jsonify({'error': 'Model not loaded'}), 500

    if not request.json or 'image' not in request.json:
        return jsonify({'error': 'No image provided'}), 400

    try:
        # Use client-sent threshold if provided
        if 'eye_threshold' in request.json:
            EYE_THRESHOLD = float(request.json['eye_threshold'])

        frame = decode_frame(request.json['image'])
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = face_landmarker.detect(mp_image)

        response = {
            'drowsy': False,
            'yawning': False,
            'eyes_closed': False,
            'face_detected': False,
            'eye_threshold': EYE_THRESHOLD
        }

        if results.face_landmarks:
            response['face_detected'] = True
            for face_landmarks in results.face_landmarks:
                # ── Yawn detection ────────────────────────────────────
                mouth_img = extract_mouth(frame, face_landmarks, w, h)
                is_yawning = False

                if mouth_img is not None:
                    yawning_prob = model.predict(mouth_img, verbose=0)[0][0]
                    is_yawning = bool(yawning_prob > 0.5)

                    if is_yawning:
                        if YAWNING_START_TIME is None:
                            YAWNING_START_TIME = time.time()
                        elif time.time() - YAWNING_START_TIME >= YAWNING_DURATION:
                            response['drowsy'] = True
                            play_buzzer()
                            drowsiness_timestamps.append(time.time())
                            check_drowsiness_time_window()
                    else:
                        YAWNING_START_TIME = None

                    response['yawning'] = is_yawning
                    response['yawn_probability'] = float(yawning_prob)

                # ── Eye detection ─────────────────────────────────────
                left_eye = np.array(
                    [(int(face_landmarks[i].x * w), int(face_landmarks[i].y * h)) for i in LEFT_EYE])
                right_eye = np.array(
                    [(int(face_landmarks[i].x * w), int(face_landmarks[i].y * h)) for i in RIGHT_EYE])
                avg_ear = float((eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0)
                response['eye_aspect_ratio'] = float(avg_ear)
                response['eyes_closed'] = avg_ear < EYE_THRESHOLD

                if response['eyes_closed']:
                    if EYES_CLOSED_START_TIME is None:
                        EYES_CLOSED_START_TIME = time.time()
                    elif time.time() - EYES_CLOSED_START_TIME >= EYES_CLOSED_DURATION:
                        response['drowsy'] = True
                        play_buzzer()
                        drowsiness_timestamps.append(time.time())
                        check_drowsiness_time_window()
                else:
                    EYES_CLOSED_START_TIME = None
        else:
            # No face detected — reset timers
            EYES_CLOSED_START_TIME = None
            YAWNING_START_TIME = None

        return jsonify(convert_to_native_types(response))

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  DriveSafe - Drowsiness Detection Backend")
    print("=" * 60)
    print(f"\n  Open http://127.0.0.1:5000 in your browser\n")
    app.run(host='0.0.0.0', port=5000, debug=True)