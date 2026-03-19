"""
DriveSafe - Standalone Drowsiness Detection System
===================================================
Uses OpenCV + MediaPipe + TensorFlow to detect drowsiness via:
  1. Eye Aspect Ratio (EAR) monitoring
  2. Yawning detection using ResNet50V2 model

Controls:
  q - Quit
  c - Recalibrate eye threshold
  s - Toggle sound on/off

Run: python app.py
"""

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import time
import os
import sys
import winsound
import threading

# ── Paths (relative to this script's directory) ──────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
YAWN_MODEL_PATH = os.path.join(SCRIPT_DIR, "resnet50v2_model.keras")
EYE_MODEL_PATH = os.path.join(SCRIPT_DIR, "resneteye.keras")

# ── MediaPipe Face Mesh Landmarks ────────────────────────────────────────────
MOUTH_LANDMARKS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ── Detection Configuration ──────────────────────────────────────────────────
EYE_THRESHOLD = 0.25          # Default, updated by calibration
EYES_CLOSED_DURATION = 1.0    # Seconds eyes must stay closed to trigger alert
YAWNING_DURATION = 3.0        # Seconds of continuous yawning to trigger alert
CALIBRATION_DURATION = 5      # Seconds for calibration phase

# ── Buzzer / Alert Configuration ─────────────────────────────────────────────
BUZZER_FREQ = 1000            # Frequency in Hz for winsound.Beep
BUZZER_DURATION_MS = 800      # Duration in ms for winsound.Beep
ALERT_ESCALATION_COUNT = 5    # Detections within window to escalate
ALERT_ESCALATION_WINDOW = 20  # Time window in seconds
ESCALATED_FREQ = 2000         # Higher pitch for escalated alert
ESCALATED_DURATION_MS = 1500  # Longer duration for escalated alert

# ── Colors (BGR) ─────────────────────────────────────────────────────────────
COLOR_GREEN = (0, 220, 100)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 220, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_DARK_BG = (30, 30, 30)
COLOR_PANEL_BG = (45, 45, 45)


def load_models():
    """Load both Keras models. Returns (yawn_model, eye_model) or exits on failure."""
    yawn_model = None
    eye_model = None

    print("=" * 60)
    print("  DriveSafe - Drowsiness Detection System")
    print("=" * 60)

    # Load yawning model
    print(f"\n[1/2] Loading yawning model: {os.path.basename(YAWN_MODEL_PATH)}")
    if os.path.exists(YAWN_MODEL_PATH):
        try:
            yawn_model = tf.keras.models.load_model(YAWN_MODEL_PATH)
            print("  ✓ Yawning model loaded successfully")
        except Exception as e:
            print(f"  ✗ Error loading yawning model: {e}")
    else:
        print(f"  ✗ Model file not found: {YAWN_MODEL_PATH}")

    # Load eye model
    print(f"\n[2/2] Loading eye model: {os.path.basename(EYE_MODEL_PATH)}")
    if os.path.exists(EYE_MODEL_PATH):
        try:
            eye_model = tf.keras.models.load_model(EYE_MODEL_PATH)
            print("  ✓ Eye model loaded successfully")
        except Exception as e:
            print(f"  ✗ Error loading eye model: {e}")
    else:
        print(f"  ✗ Model file not found: {EYE_MODEL_PATH}")

    if yawn_model is None:
        print("\n[FATAL] Yawning model is required but could not be loaded.")
        print("  Make sure 'resnet50v2_model.keras' is in the project folder.")
        sys.exit(1)

    print("\n" + "=" * 60)
    return yawn_model, eye_model


def extract_mouth(frame, landmarks, w, h):
    """Extract and preprocess mouth region from face landmarks."""
    points = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h))
                       for i in MOUTH_LANDMARKS])
    x_min, y_min = np.min(points, axis=0)
    x_max, y_max = np.max(points, axis=0)
    margin = 10
    x_min, y_min = max(0, x_min - margin), max(0, y_min - margin)
    x_max, y_max = min(w, x_max + margin), min(h, y_max + margin)
    mouth_img = frame[y_min:y_max, x_min:x_max]
    if mouth_img.size == 0:
        return None, None
    mouth_rect = (x_min, y_min, x_max, y_max)
    mouth_input = cv2.resize(mouth_img, (224, 224)) / 255.0
    return np.expand_dims(mouth_input, axis=0), mouth_rect


def eye_aspect_ratio(eye_points):
    """Compute Eye Aspect Ratio (EAR) from 6 landmark points."""
    A = np.linalg.norm(eye_points[1] - eye_points[5])
    B = np.linalg.norm(eye_points[2] - eye_points[4])
    C = np.linalg.norm(eye_points[0] - eye_points[3])
    if C == 0:
        return 0.0
    return float((A + B) / (2.0 * C))


def get_eye_points(face_landmarks, indices, w, h):
    """Extract eye points as numpy array from face landmarks."""
    return np.array([(int(face_landmarks.landmark[i].x * w),
                      int(face_landmarks.landmark[i].y * h))
                     for i in indices])


def play_buzzer(freq=BUZZER_FREQ, duration=BUZZER_DURATION_MS):
    """Play buzzer sound in a separate thread (non-blocking)."""
    def _beep():
        try:
            winsound.Beep(freq, duration)
        except Exception:
            pass
    threading.Thread(target=_beep, daemon=True).start()


def draw_rounded_rect(img, pt1, pt2, color, thickness=-1, radius=10):
    """Draw a rounded rectangle on the image."""
    x1, y1 = pt1
    x2, y2 = pt2
    if thickness == -1:
        # Filled rounded rectangle
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1)


def draw_status_panel(frame, status_data):
    """Draw a semi-transparent status panel on the frame."""
    h, w = frame.shape[:2]
    panel_h = 140
    overlay = frame.copy()

    # Bottom panel background
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Divider line
    cv2.line(frame, (0, h - panel_h), (w, h - panel_h), COLOR_PANEL_BG, 2)

    y_base = h - panel_h + 25

    # Title
    cv2.putText(frame, "DriveSafe Monitor", (15, y_base),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1, cv2.LINE_AA)

    # Status indicators
    y_row1 = y_base + 30
    y_row2 = y_row1 + 30
    y_row3 = y_row2 + 30

    # Face status
    face_color = COLOR_GREEN if status_data['face_detected'] else COLOR_RED
    cv2.circle(frame, (25, y_row1 - 5), 6, face_color, -1)
    cv2.putText(frame, f"Face: {'Detected' if status_data['face_detected'] else 'Not Found'}",
                (40, y_row1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

    # Eyes status
    eye_color = COLOR_RED if status_data['eyes_closed'] else COLOR_GREEN
    cv2.circle(frame, (25, y_row2 - 5), 6, eye_color, -1)
    eye_text = "Closed" if status_data['eyes_closed'] else "Open"
    cv2.putText(frame, f"Eyes: {eye_text}  |  EAR: {status_data['ear']:.3f}",
                (40, y_row2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

    # Yawn status
    yawn_color = COLOR_RED if status_data['yawning'] else COLOR_GREEN
    cv2.circle(frame, (25, y_row3 - 5), 6, yawn_color, -1)
    yawn_text = "Yawning!" if status_data['yawning'] else "Normal"
    prob_text = f"  |  Prob: {status_data['yawn_prob']:.2f}" if status_data['yawn_prob'] >= 0 else ""
    cv2.putText(frame, f"Mouth: {yawn_text}{prob_text}",
                (40, y_row3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

    # Right side info
    x_right = w - 280

    # Threshold
    cv2.putText(frame, f"Eye Threshold: {status_data['threshold']:.3f}",
                (x_right, y_row1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_YELLOW, 1, cv2.LINE_AA)

    # Sound status
    sound_text = "ON" if status_data['sound_on'] else "OFF"
    sound_color = COLOR_GREEN if status_data['sound_on'] else COLOR_RED
    cv2.putText(frame, f"Sound: {sound_text}",
                (x_right, y_row2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sound_color, 1, cv2.LINE_AA)

    # Alert count
    cv2.putText(frame, f"Alerts: {status_data['alert_count']}",
                (x_right, y_row3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

    # Controls help
    cv2.putText(frame, "[Q] Quit  [C] Calibrate  [S] Sound",
                (x_right - 30, y_base), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)


def draw_drowsy_alert(frame):
    """Draw a large drowsy alert overlay on the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Red tinted overlay
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    # Alert box in center
    box_w, box_h = 500, 120
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2 - 40
    x2 = x1 + box_w
    y2 = y1 + box_h

    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_RED, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_WHITE, 3)

    # Warning icon (triangle)
    tri_cx = x1 + 50
    tri_cy = y1 + box_h // 2
    pts = np.array([[tri_cx, tri_cy - 25], [tri_cx - 22, tri_cy + 20],
                     [tri_cx + 22, tri_cy + 20]], np.int32)
    cv2.fillPoly(frame, [pts], COLOR_YELLOW)
    cv2.putText(frame, "!", (tri_cx - 7, tri_cy + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_BLACK, 3, cv2.LINE_AA)

    # Alert text
    cv2.putText(frame, "DROWSY ALERT!", (x1 + 90, y1 + 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_WHITE, 3, cv2.LINE_AA)
    cv2.putText(frame, "Wake up! Stay alert!", (x1 + 120, y1 + 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_YELLOW, 2, cv2.LINE_AA)

    # Flashing border
    if int(time.time() * 4) % 2 == 0:
        cv2.rectangle(frame, (5, 5), (w - 5, h - 5), COLOR_RED, 8)


def draw_eye_contours(frame, left_eye_pts, right_eye_pts, eyes_closed):
    """Draw eye contours on the frame."""
    color = COLOR_RED if eyes_closed else COLOR_GREEN
    hull_left = cv2.convexHull(left_eye_pts)
    hull_right = cv2.convexHull(right_eye_pts)
    cv2.drawContours(frame, [hull_left], -1, color, 2)
    cv2.drawContours(frame, [hull_right], -1, color, 2)


def draw_mouth_rect(frame, mouth_rect, is_yawning):
    """Draw rectangle around mouth region."""
    if mouth_rect is not None:
        color = COLOR_RED if is_yawning else COLOR_GREEN
        cv2.rectangle(frame, (mouth_rect[0], mouth_rect[1]),
                      (mouth_rect[2], mouth_rect[3]), color, 2)


def calibrate(cap, face_mesh):
    """Run calibration phase — user keeps eyes open normally for N seconds."""
    global EYE_THRESHOLD

    print(f"\n[CALIBRATION] Keep your eyes OPEN normally for {CALIBRATION_DURATION} seconds...")
    ear_values = []
    start_time = time.time()

    while time.time() - start_time < CALIBRATION_DURATION:
        ret, frame = cap.read()
        if not ret:
            continue

        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        elapsed = time.time() - start_time
        remaining = CALIBRATION_DURATION - elapsed
        progress = elapsed / CALIBRATION_DURATION

        # Draw calibration UI
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), COLOR_DARK_BG, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        cv2.putText(frame, "CALIBRATING - Keep eyes open normally",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_YELLOW, 2, cv2.LINE_AA)

        # Progress bar
        bar_x, bar_y, bar_w, bar_h = 15, 50, w - 30, 15
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * progress), bar_y + bar_h), COLOR_GREEN, -1)

        cv2.putText(frame, f"{remaining:.1f}s remaining",
                    (bar_x + bar_w - 150, bar_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                left_eye = get_eye_points(face_landmarks, LEFT_EYE, w, h)
                right_eye = get_eye_points(face_landmarks, RIGHT_EYE, w, h)
                ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
                ear_values.append(ear)

                # Draw eye contours during calibration
                draw_eye_contours(frame, left_eye, right_eye, False)

                cv2.putText(frame, f"EAR: {ear:.3f}", (15, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "No face detected - look at camera",
                        (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_RED, 1, cv2.LINE_AA)

        cv2.imshow("DriveSafe - Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return False

    if len(ear_values) > 0:
        avg_ear = np.mean(ear_values)
        # Set threshold slightly below the average open-eye EAR
        EYE_THRESHOLD = avg_ear - 0.04
        print(f"  ✓ Calibration complete!")
        print(f"  Average EAR (open eyes): {avg_ear:.3f}")
        print(f"  Eye threshold set to: {EYE_THRESHOLD:.3f}")
    else:
        print("  ✗ No face detected during calibration. Using default threshold.")
        EYE_THRESHOLD = 0.25

    return True


def main():
    global EYE_THRESHOLD

    # ── Load Models ───────────────────────────────────────────────────────────
    yawn_model, eye_model = load_models()

    # ── Initialize MediaPipe ──────────────────────────────────────────────────
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # ── Open Webcam ───────────────────────────────────────────────────────────
    print("\n[CAMERA] Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  Camera 0 failed, trying camera 1...")
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("  ✗ Could not open any camera. Exiting.")
        sys.exit(1)

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("  ✓ Camera opened successfully\n")

    # ── Create Window ─────────────────────────────────────────────────────────
    window_name = "DriveSafe - Drowsiness Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)

    # ── Run Calibration ───────────────────────────────────────────────────────
    if not calibrate(cap, face_mesh):
        cap.release()
        cv2.destroyAllWindows()
        return

    # ── Detection State ───────────────────────────────────────────────────────
    eyes_closed_start = None
    yawning_start = None
    is_drowsy = False
    drowsy_display_until = 0
    alert_count = 0
    alert_timestamps = []
    sound_enabled = True
    buzzer_playing = False
    last_buzzer_time = 0

    print("\n[RUNNING] Drowsiness detection active!")
    print("  Controls: [Q] Quit  [C] Recalibrate  [S] Toggle Sound\n")

    # ── Main Loop ─────────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("  ✗ Failed to read from camera")
            break

        frame = cv2.flip(frame, 1)  # Mirror for natural view
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        # Current status for panel
        status = {
            'face_detected': False,
            'eyes_closed': False,
            'yawning': False,
            'ear': 0.0,
            'yawn_prob': -1.0,
            'threshold': EYE_THRESHOLD,
            'sound_on': sound_enabled,
            'alert_count': alert_count,
        }

        current_drowsy = False

        if results.multi_face_landmarks:
            status['face_detected'] = True

            for face_landmarks in results.multi_face_landmarks:
                # ── Eye Detection ─────────────────────────────────────────
                left_eye = get_eye_points(face_landmarks, LEFT_EYE, w, h)
                right_eye = get_eye_points(face_landmarks, RIGHT_EYE, w, h)
                left_ear = eye_aspect_ratio(left_eye)
                right_ear = eye_aspect_ratio(right_eye)
                avg_ear = (left_ear + right_ear) / 2.0

                status['ear'] = avg_ear
                eyes_closed = avg_ear < EYE_THRESHOLD
                status['eyes_closed'] = eyes_closed

                # Draw eye contours
                draw_eye_contours(frame, left_eye, right_eye, eyes_closed)

                # Eye closure timer
                if eyes_closed:
                    if eyes_closed_start is None:
                        eyes_closed_start = time.time()
                    elif time.time() - eyes_closed_start >= EYES_CLOSED_DURATION:
                        current_drowsy = True
                else:
                    eyes_closed_start = None

                # ── Yawn Detection ────────────────────────────────────────
                mouth_input, mouth_rect = extract_mouth(
                    frame, face_landmarks.landmark, w, h)

                if mouth_input is not None:
                    yawn_prob = float(yawn_model.predict(mouth_input, verbose=0)[0][0])
                    is_yawning = yawn_prob > 0.5
                    status['yawn_prob'] = yawn_prob
                    status['yawning'] = is_yawning

                    # Draw mouth rectangle
                    draw_mouth_rect(frame, mouth_rect, is_yawning)

                    # Yawning timer
                    if is_yawning:
                        if yawning_start is None:
                            yawning_start = time.time()
                        elif time.time() - yawning_start >= YAWNING_DURATION:
                            current_drowsy = True
                    else:
                        yawning_start = None

        else:
            # No face detected — reset timers
            eyes_closed_start = None
            yawning_start = None

        # ── Handle Drowsiness Alert ───────────────────────────────────────
        if current_drowsy:
            is_drowsy = True
            drowsy_display_until = time.time() + 3.0  # Show alert for 3 seconds

            # Play buzzer (rate-limited to avoid overlapping)
            if sound_enabled and (time.time() - last_buzzer_time) > 1.5:
                alert_count += 1
                status['alert_count'] = alert_count
                alert_timestamps.append(time.time())
                last_buzzer_time = time.time()

                # Clean old timestamps
                alert_timestamps = [t for t in alert_timestamps
                                    if time.time() - t <= ALERT_ESCALATION_WINDOW]

                # Escalated alert if too many detections in window
                if len(alert_timestamps) >= ALERT_ESCALATION_COUNT:
                    print("  ⚠ ESCALATED ALERT: Driver is very drowsy!")
                    play_buzzer(ESCALATED_FREQ, ESCALATED_DURATION_MS)
                    alert_timestamps = []  # Reset after escalation
                else:
                    play_buzzer()

        if time.time() > drowsy_display_until:
            is_drowsy = False

        # ── Draw UI ───────────────────────────────────────────────────────
        # Top status bar
        top_bar_color = COLOR_RED if is_drowsy else (0, 130, 60)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 35), top_bar_color, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        status_text = "⚠ DROWSY - WAKE UP!" if is_drowsy else "✓ AWAKE - Monitoring Active"
        cv2.putText(frame, status_text, (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_WHITE, 2, cv2.LINE_AA)

        # Drowsy alert overlay
        if is_drowsy:
            draw_drowsy_alert(frame)

        # Bottom status panel
        draw_status_panel(frame, status)

        # ── Show Frame ────────────────────────────────────────────────────
        cv2.imshow(window_name, frame)

        # ── Handle Keyboard Input ─────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n[EXIT] Shutting down...")
            break

        elif key == ord('c'):
            print("\n[RECALIBRATE] Starting recalibration...")
            eyes_closed_start = None
            yawning_start = None
            calibrate(cap, face_mesh)

        elif key == ord('s'):
            sound_enabled = not sound_enabled
            state = "ON" if sound_enabled else "OFF"
            print(f"  Sound toggled: {state}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("  ✓ Cleanup complete. Goodbye!\n")


if __name__ == '__main__':
    main()
