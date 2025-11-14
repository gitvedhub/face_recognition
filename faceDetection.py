import cv2
import mediapipe as mp
import time
import csv
import os
import warnings
from datetime import datetime
import numpy as np
import winsound

# --- Suppress TensorFlow / Mediapipe warnings ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")

# --- Mediapipe setup ---
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

# --- Webcam feed ---
cap = cv2.VideoCapture(0)

# --- Config ---
GAZE_AWAY_THRESHOLD = 7
FACE_MISSING_THRESHOLD = 3
UPDATE_INTERVAL = 30
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv")

# --- Create log file ---
with open(LOG_FILE, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Timestamp", "Event", "Details"])

def log_event(event, details=""):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([timestamp, event, details])
    print(f"[{timestamp}] {event}: {details}")

def play_alert_sound():
    try:
        winsound.Beep(1000, 400)
    except Exception as e:
        print("Sound error:", e)

# --- Initialize Mediapipe Models ---
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.6)
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.6, min_tracking_confidence=0.6)

# --- Tracking Variables ---
last_gaze_forward = time.time()
last_face_seen = time.time()
last_log_time = 0
alert_triggered = False
expression_buffer = []
stable_expression = "Neutral"
prev_frame_gray = None  # for motion detection

print("✅ Interview Monitor started. Press ESC or close window to exit.")

def is_human_face(frame, bbox):
    """Check if the detected face area likely belongs to a real human."""
    x, y, w, h = bbox
    h_img, w_img, _ = frame.shape
    x, y = max(0, x), max(0, y)
    face_crop = frame[y:y+h, x:x+w]
    if face_crop.size == 0:
        return False

    # --- Check for skin color (simple heuristic in HSV space) ---
    hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([50, 255, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_ratio = cv2.countNonZero(skin_mask) / (face_crop.shape[0] * face_crop.shape[1])

    if skin_ratio < 0.15:  # Too low skin area (e.g., toy face, mask)
        return False

    # --- Optional: add movement check for liveness ---
    return True

while True:
    success, frame = cap.read()
    if not success:
        print("❌ Camera not accessible.")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detection_results = face_detection.process(rgb)
    mesh_results = face_mesh.process(rgb)
    h, w, _ = frame.shape

    gaze_forward = True
    current_expression = "Neutral"
    current_time = time.time()
    color = (255, 255, 255)

    if detection_results.detections:
        human_faces = []
        for detection in detection_results.detections:
            bbox = detection.location_data.relative_bounding_box
            x, y, w_box, h_box = int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h)
            if is_human_face(frame, (x, y, w_box, h_box)):
                human_faces.append((x, y, w_box, h_box))

        if human_faces:
            for (x, y, w_box, h_box) in human_faces:
                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

                # Expression estimation
                if mesh_results.multi_face_landmarks:
                    for face_landmarks in mesh_results.multi_face_landmarks:
                        mouth_top = face_landmarks.landmark[13]
                        mouth_bottom = face_landmarks.landmark[14]
                        mouth_gap = abs(mouth_bottom.y - mouth_top.y)

                        if mouth_gap > 0.06:
                            current_expression = "Happy"
                            color = (0, 255, 255)
                        elif 0.035 < mouth_gap <= 0.06:
                            current_expression = "Confident"
                            color = (0, 255, 0)
                        else:
                            current_expression = "Neutral"

                expression_buffer.append(current_expression)
                if len(expression_buffer) > 10:
                    expression_buffer.pop(0)
                stable_expression = max(set(expression_buffer), key=expression_buffer.count)

                cv2.putText(frame, "Human face detected", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 255, 50), 2)
                cv2.putText(frame, f"Expression: {stable_expression}", (x, y + h_box + 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                last_face_seen = current_time

        else:
            cv2.putText(frame, "Non-human face ignored", (40, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    else:
        if current_time - last_face_seen > FACE_MISSING_THRESHOLD:
            cv2.putText(frame, "ALERT: Please stay in frame!", (40, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if not alert_triggered:
                play_alert_sound()
                log_event("Face Missing", "No face detected for several seconds")
                alert_triggered = True
        else:
            cv2.putText(frame, "Searching for face...", (40, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # --- Periodic Logging (every 30 seconds) ---
    if current_time - last_log_time > UPDATE_INTERVAL:
        log_event("Periodic Update", f"Expression: {stable_expression}")
        last_log_time = current_time

    cv2.imshow("🎥 Interview Monitor (Human-only Face Detection)", frame)
    key = cv2.waitKey(5)
    if key == 27 or cv2.getWindowProperty("🎥 Interview Monitor (Human-only Face Detection)", cv2.WND_PROP_VISIBLE) < 1:
        log_event("Session Ended", "User exited the program")
        break

cap.release()
cv2.destroyAllWindows()
