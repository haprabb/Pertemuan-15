import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import threading

# ------------------- Voice -------------------
engine = pyttsx3.init()
engine.setProperty('rate', 170)
engine.setProperty('volume', 1.0)

def speak(text):
    threading.Thread(target=lambda: engine.say(text) or engine.runAndWait()).start()

# ------------------- Pose -------------------
mp_pose = mp.solutions.pose
mp_gambar = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

kamera = cv2.VideoCapture(0)

penghitung = {"Squat": 0, "Curl": 0}
status = {"Squat": False, "Curl": False}
voice_flag = {"Squat": False, "Curl": False}  # untuk suara 10 reps

def hitung_sudut(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    ba = a - b
    bc = c - b
    sudut_kosinus = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    sudut = np.arccos(np.clip(sudut_kosinus, -1.0, 1.0))
    return np.degrees(sudut)

while kamera.isOpened():
    ret, frame = kamera.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gambar_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hasil = pose.process(gambar_rgb)
    gerakan_sekarang = None

    if hasil.pose_landmarks:
        landmark = hasil.pose_landmarks.landmark

        # Landmark penting
        pinggul_kiri = landmark[mp_pose.PoseLandmark.LEFT_HIP]
        pinggul_kanan = landmark[mp_pose.PoseLandmark.RIGHT_HIP]
        lutut_kiri = landmark[mp_pose.PoseLandmark.LEFT_KNEE]
        lutut_kanan = landmark[mp_pose.PoseLandmark.RIGHT_KNEE]
        pergelangan_kaki_kiri = landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
        pergelangan_kaki_kanan = landmark[mp_pose.PoseLandmark.RIGHT_ANKLE]
        bahu_kiri = landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        bahu_kanan = landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        siku_kiri = landmark[mp_pose.PoseLandmark.LEFT_ELBOW]
        siku_kanan = landmark[mp_pose.PoseLandmark.RIGHT_ELBOW]
        pergelangan_tangan_kiri = landmark[mp_pose.PoseLandmark.LEFT_WRIST]
        pergelangan_tangan_kanan = landmark[mp_pose.PoseLandmark.RIGHT_WRIST]

        # ---------------- Squat ----------------
        sudut_lutut = (hitung_sudut(pinggul_kiri, lutut_kiri, pergelangan_kaki_kiri) +
                       hitung_sudut(pinggul_kanan, lutut_kanan, pergelangan_kaki_kanan)) / 2
        if sudut_lutut < 90 and not status["Squat"]:
            status["Squat"] = True
        elif sudut_lutut > 160 and status["Squat"]:
            status["Squat"] = False
            penghitung["Squat"] += 1
            gerakan_sekarang = "Squat"
            if penghitung["Squat"] % 10 == 0 and not voice_flag["Squat"]:
                speak(f"Good job! {penghitung['Squat']} Squat")
                voice_flag["Squat"] = True
            elif penghitung["Squat"] % 10 != 0:
                voice_flag["Squat"] = False

        # ---------------- Curl ----------------
        sudut_siku = (hitung_sudut(bahu_kiri, siku_kiri, pergelangan_tangan_kiri) +
                      hitung_sudut(bahu_kanan, siku_kanan, pergelangan_tangan_kanan)) / 2
        if sudut_siku < 60 and not status["Curl"]:
            status["Curl"] = True
        elif sudut_siku > 150 and status["Curl"]:
            status["Curl"] = False
            penghitung["Curl"] += 1
            gerakan_sekarang = "Curl"
            if penghitung["Curl"] % 10 == 0 and not voice_flag["Curl"]:
                speak(f"Good job! {penghitung['Curl']}  Curl")
                voice_flag["Curl"] = True
            elif penghitung["Curl"] % 10 != 0:
                voice_flag["Curl"] = False

        mp_gambar.draw_landmarks(frame, hasil.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # ---------------- UI Overlay ----------------
    overlay = frame.copy()
    h, w, _ = frame.shape

    # Semi-transparent panel kiri
    cv2.rectangle(overlay, (0,0), (250,h), (0,0,0), -1)
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Counter & progress bar
    y0 = 50
    for gerakan, jumlah in penghitung.items():
        cv2.putText(frame, f'{gerakan}: {jumlah}', (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        # Progress bar
        bar_length = 150
        filled = int((jumlah % 10)/10 * bar_length)
        cv2.rectangle(frame, (20, y0+25), (20+bar_length, y0+35), (50,50,50), -1)
        cv2.rectangle(frame, (20, y0+25), (20+filled, y0+35), (0,255,0), -1)
        y0 += 60

    # Highlight gerakan sekarang
    if gerakan_sekarang:
        cv2.putText(frame, f'{gerakan_sekarang}!', (w//2-100, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 4)

    cv2.imshow("Pose Tracker UI", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

kamera.release()
cv2.destroyAllWindows()
