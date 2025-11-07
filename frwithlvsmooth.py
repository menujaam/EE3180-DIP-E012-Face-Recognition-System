import cv2
import dlib
import os
import math
import time
import numpy as np
import face_recognition
from scipy.spatial import distance as dist
import warnings
import json

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------- Paths & Models ---------------------- #
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HAAR_PATH = os.path.join(SCRIPT_DIR, 'dataset', 'haarcascade_frontalface_default.xml')
PRED_PATH = os.path.join(SCRIPT_DIR, 'dataset', 'shape_predictor_68_face_landmarks.dat')

frontal_face_cascade = cv2.CascadeClassifier(HAAR_PATH)
if frontal_face_cascade.empty():
    raise FileNotFoundError(f"Cannot load Haar cascade at {HAAR_PATH}")

if not os.path.exists(PRED_PATH):
    raise FileNotFoundError(f"Cannot find dlib predictor at {PRED_PATH}")
predictor = dlib.shape_predictor(PRED_PATH)

# ---------------------- Face Confidence ---------------------- #
def face_confidence(face_distance, face_match_threshold=0.6):
    range_val = (1.0 - face_match_threshold)
    linear_val = (1.0 - face_distance) / (range_val * 2.0)
    if face_distance > face_match_threshold:
        return round(linear_val * 100, 2)
    else:
        value = (linear_val + ((1.0 - linear_val) *
                 math.pow((linear_val - 0.5) * 2, 0.2))) * 100
        return round(value, 2)

# ---------------------- Eye Aspect Ratio (Blink) ---------------------- #
EYE_AR_THRESH = 0.23
EYE_AR_CONSEC_FRAMES = 2

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# ---------------------- Main Class ---------------------- #
class FaceRecognitionSystem:
    """
    Multi-user version:
    JSON schema = [
        {"name": "Alice", "encoding": [ ...128 floats... ]},
        {"name": "Bob",   "encoding": [ ... ] }
    ]
    """
    def __init__(self):
        self.data_file = os.path.join(SCRIPT_DIR, "registered_faces.json")
        self.people = []  # list of dicts: {"name": str, "encoding": list[float]}
        self.load_registered_faces()

    # ---------------------- Storage ---------------------- #
    def save_registered_faces(self):
        with open(self.data_file, "w", encoding="utf-8") as f:
            json.dump(self.people, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Saved {len(self.people)} registered face(s) → {self.data_file}")

    def load_registered_faces(self):
        if not os.path.exists(self.data_file) or os.path.getsize(self.data_file) == 0:
            self.people = []
            self.save_registered_faces()
            print("[INFO] No registered faces yet.")
            return
        try:
            with open(self.data_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                # ensure encodings are lists of floats
                self.people = []
                for p in data:
                    if "name" in p and "encoding" in p:
                        enc = np.array(p["encoding"], dtype=np.float32).tolist()
                        self.people.append({"name": p["name"], "encoding": enc})
                print(f"[INFO] Loaded {len(self.people)} face(s).")
            else:
                print("[WARN] DB format unexpected. Resetting.")
                self.people = []
                self.save_registered_faces()
        except Exception as e:
            print(f"[WARN] Failed to read DB: {e}. Resetting.")
            backup = self.data_file + ".corrupt"
            try: os.replace(self.data_file, backup)
            except OSError: pass
            self.people = []
            self.save_registered_faces()

    # ---------------------- Utilities ---------------------- #
    def capture_face_encoding(self, frame):
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        face_locations = face_recognition.face_locations(rgb, model="hog")
        if len(face_locations) != 1:
            return None, None
        encoding = face_recognition.face_encodings(rgb, face_locations)[0]
        return encoding, face_locations[0]

    def list_users(self):
        print("\nRegistered users:")
        if not self.people:
            print("(none)")
        for i, p in enumerate(self.people, 1):
            print(f"{i}. {p['name']}")

    def delete_user(self, name):
        before = len(self.people)
        self.people = [p for p in self.people if p["name"].lower() != name.lower()]
        self.save_registered_faces()
        print(f"Deleted {before - len(self.people)} entrie(s) for '{name}'.")

    # ---------------------- Registration (Multi-user) ---------------------- #
    def register_face(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW = more reliable on Windows
        if not cap.isOpened():
            print("[ERR] Camera not found! Check privacy settings.")
            return False

        name = input("Enter name to register: ").strip()
        if not name:
            print("[ERR] Name is required.")
            cap.release(); cv2.destroyAllWindows(); return False

        # Remove prior entry with same name to avoid duplicates
        self.people = [p for p in self.people if p["name"].lower() != name.lower()]

        print("Align your face. Click the preview window, then press SPACE or 's' to capture. (q to quit)")
        last_reason = ""

        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERR] Cannot read from camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = np.ascontiguousarray(frame[:, :, ::-1])
            locs = face_recognition.face_locations(rgb, model="hog")

            if len(locs) == 1:
                t, r, b, l = locs[0]
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                msg = "✓ One face detected. Press SPACE/'s' to capture."
                color = (0, 255, 0); last_reason = "ready"
            elif len(locs) == 0:
                msg = "No face detected. Move closer / better lighting."
                color = (0, 255, 255); last_reason = "no_face"
            else:
                msg = "Multiple faces detected. Ensure only you are in frame."
                color = (0, 255, 255); last_reason = "multi_face"

            cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow("Register Face", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                print("[INFO] Registration cancelled.")
                cap.release(); cv2.destroyAllWindows()
                return False

            if key in (ord(' '), ord('s')) and len(locs) == 1:
                enc = face_recognition.face_encodings(rgb, locs)[0]
                self.people.append({"name": name, "encoding": enc.tolist()})
                self.save_registered_faces()
                print(f"✓ Registered {name}. Total users: {len(self.people)}")
                break
            elif key in (ord(' '), ord('s')):
                print("[INFO] Capture blocked:", "no face" if last_reason == "no_face" else "multiple faces")

        cap.release()
        cv2.destroyAllWindows()
        return True

    # ---------------------- Liveness (unchanged) ---------------------- #
    def liveness_check(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Camera not found!")
            return False

        COUNTER = 0
        blink_detected = False
        head_turns = {"LEFT": False, "CENTER": False, "RIGHT": False}
        start_time = time.time()
        TIME_LIMIT = 30
        direction = "CENTER"
        current_instruction = "Face forward (CENTER) to begin"

        print("\n=== LIVENESS DETECTION STARTED ===")
        print("Instructions: Look CENTER, then turn LEFT, then RIGHT, and blink once.\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = frontal_face_cascade.detectMultiScale(gray, 1.1, 5)

            for (x, y, w, h) in faces:
                rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
                shape = predictor(gray, rect)
                landmarks = np.array([[p.x, p.y] for p in shape.parts()])

                # Blink
                left_eye = landmarks[36:42]
                right_eye = landmarks[42:48]
                ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
                if ear < EYE_AR_THRESH:
                    COUNTER += 1
                else:
                    if COUNTER >= EYE_AR_CONSEC_FRAMES:
                        blink_detected = True
                    COUNTER = 0

                # Head movement
                nose_x = landmarks[33][0]
                left_cheek = landmarks[0][0]
                right_cheek = landmarks[16][0]
                face_center = (left_cheek + right_cheek) / 2
                offset = nose_x - face_center

                if offset < -25:
                    head_turns["LEFT"] = True; direction = "LEFT"
                elif offset > 25:
                    head_turns["RIGHT"] = True; direction = "RIGHT"
                else:
                    head_turns["CENTER"] = True; direction = "CENTER"

                # Instructions
                if not head_turns["CENTER"]:
                    current_instruction = "Face forward (CENTER)"
                elif not head_turns["LEFT"]:
                    current_instruction = "Turn your head LEFT"
                elif not head_turns["RIGHT"]:
                    current_instruction = "Turn your head RIGHT"
                elif not blink_detected:
                    current_instruction = "Blink your eyes"
                else:
                    current_instruction = "All actions completed !"

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"Dir: {direction}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Timer & HUD
            elapsed = time.time() - start_time
            remaining = TIME_LIMIT - int(elapsed)
            cv2.putText(frame, f"Time Left: {remaining}s", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255) if remaining > 10 else (0, 0, 255), 2)
            progress = int(blink_detected) + sum(head_turns.values())
            cv2.putText(frame, f"Progress: {progress}/4 actions done", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if progress == 4 else (255, 255, 0), 2)
            cv2.putText(frame, current_instruction, (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Blink: {'Yes' if blink_detected else 'No'}", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if blink_detected else (0, 0, 255), 2)
            cv2.putText(frame, f"L:{head_turns['LEFT']} C:{head_turns['CENTER']} R:{head_turns['RIGHT']}",
                        (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow("Liveness Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release(); cv2.destroyAllWindows()
                return False

            if blink_detected and all(head_turns.values()):
                print("\n✅ Liveness confirmed (Blink + Head Movements Detected)!")
                self.show_final_overlay("Access Granted !", (0, 255, 0))
                return True

            if elapsed > TIME_LIMIT:
                print("\n❌ Liveness failed: 30s time limit exceeded — access denied.")
                self.show_final_overlay("Access Denied !", (0, 0, 255))
                return False

    # ---------------------- Overlay ---------------------- #
    def show_final_overlay(self, message, color):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return
        ok, frame = cap.read()
        if not ok:
            cap.release(); return
        frame = cv2.flip(frame, 1)
        overlay = frame.copy()
        frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
        cv2.putText(frame, message, (80, 270),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
        cv2.imshow("Liveness Detection", frame)
        cv2.waitKey(3000)
        cap.release()
        cv2.destroyAllWindows()

    # ---------------------- Verification (Multi-user) ---------------------- #
    def verify_face(self):
        if not self.people:
            print("No faces registered! Please register first.")
            return False

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Camera not found!")
            return False

        verified = False
        print("Align your face with the camera for verification...")

        start_time = time.time()
        HOLD_DURATION = 8  # show result before next step
        threshold = 0.6

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            encoding, loc = self.capture_face_encoding(frame)

            if encoding is not None:
                enc_matrix = np.array([p["encoding"] for p in self.people], dtype=np.float32)
                dists = face_recognition.face_distance(enc_matrix, encoding)
                best_idx = int(np.argmin(dists))
                best_dist = float(dists[best_idx])
                best_name = self.people[best_idx]["name"]
                confidence = face_confidence(best_dist, face_match_threshold=threshold)

                top, right, bottom, left = loc
                if best_dist < threshold:
                    verified = True
                    color = (0, 255, 0)
                    message = f"Verified: {best_name}"
                else:
                    verified = False
                    color = (0, 0, 255)
                    message = "Access Denied"

                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(frame, message, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"Confidence: {confidence}%", (left, bottom + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Verification", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release(); cv2.destroyAllWindows()
                print("Verification cancelled by user.")
                return False

            if encoding is not None:
                time.sleep(HOLD_DURATION)
                break

        cap.release()
        cv2.destroyAllWindows()

        if verified:
            print("\nFace recognized. Proceeding to liveness test...")
            if self.liveness_check():
                print(f"\n✅ Access Granted")
                return True
            else:
                print("\n❌ Liveness Failed: Access Denied.")
                return False
        else:
            print("\n❌ Face not recognized — Access Denied.")
            self.show_final_overlay("Access Denied ✖", (0, 0, 255))
            return False

    # ---------------------- Menu ---------------------- #
    def run(self):
        while True:
            print("\n==============================")
            print(" FACE RECOGNITION SYSTEM ")
            print("==============================")
            print("1. Register Face")
            print("2. Verify Face")
            print("3. List Users")
            print("4. Delete User")
            print("5. Exit")
            choice = input("\nEnter choice: ").strip()
            if choice == '1':
                self.register_face()
            elif choice == '2':
                self.verify_face()
            elif choice == '3':
                self.list_users()
            elif choice == '4':
                name = input("Enter exact name to delete: ").strip()
                if name: self.delete_user(name)
            elif choice == '5':
                print("Goodbye!")
                break
            else:
                print("Invalid choice. Please try again.")

if __name__ == "__main__":
    FaceRecognitionSystem().run()
