import cv2
import numpy as np
import torch
import threading
import queue
from collections import deque
import time

from detection.human_detector import HumanDetector
from detection.weapon_detector import WeaponDetector
from models.c3d_model import C3D
from models.quantum_classifier import QuantumClassifier
from utils.preprocessing import preprocess_frame
from utils.alert_system import AlertSystem


class SurveillanceSystem:

    # Initializes the surveillance system.
    # Loads detectors, AI models, queues, thresholds, and GPU configuration.
    def __init__(self):

        # -------------------------
        # DETECTORS
        # -------------------------
        # HumanDetector detects if a person is present in the frame.
        # WeaponDetector detects weapons like knife, scissors, gun, pistol etc.

        self.human_detector = HumanDetector()
        self.weapon_detector = WeaponDetector()

        # -------------------------
        # AI MODELS
        # -------------------------
        self.quantum_model = QuantumClassifier()
        self.c3d_model = C3D()

        # -------------------------
        # FRAME BUFFER FOR 3D CNN
        # -------------------------
        # Stores recent frames used for violence detection
        self.frame_buffer = deque(maxlen=50)
        self.sequence_length = 50

        # -------------------------
        # ALERT SYSTEM
        # -------------------------
        self.alert = AlertSystem("ADD YOUR BOT TOKEN HERE", "ADD YOUR CHAT ID HERE")

        # -------------------------
        # THREAD QUEUES
        # -------------------------
        self.frame_queue = queue.Queue(maxsize=5)
        self.alert_queue = queue.Queue(maxsize=10)
        self.display_queue = queue.Queue(maxsize=2)

        # -------------------------
        # CONTROL FLAGS
        # -------------------------
        self.running = False
        self.capture_thread = None
        self.detection_thread = None
        self.display_thread = None

        # -------------------------
        # PERFORMANCE MONITORING
        # -------------------------
        self.frame_count = 0
        self.fps = 0
        self.last_fps_time = time.time()

        # -------------------------
        # RESOLUTIONS
        # -------------------------
        self.detection_resolution = (640, 480)
        self.display_resolution = (854, 480)

        # -------------------------
        # CONFIDENCE THRESHOLDS
        # -------------------------
        self.weapon_conf_threshold = 0.25
        self.alert_threshold = 0.3   # Alert when confidence >= 30%
        self.violence_threshold = 0.6

        # -------------------------
        # ALERT COOLDOWN CONTROL
        # -------------------------
        self.detected_weapons = {}
        self.weapon_cooldown = 2

        # -------------------------
        # GPU OPTIMIZATION
        # -------------------------
        self.use_gpu = torch.cuda.is_available()

        if self.use_gpu:
            self.c3d_model = self.c3d_model.cuda()
            self.c3d_model = self.c3d_model.half()

        print("=" * 60)
        print("SURVEILLANCE SYSTEM - DETECTION FOCUSED")
        print("=" * 60)
        print(f"Detection Resolution: {self.detection_resolution}")
        print(f"Weapon Threshold: {self.weapon_conf_threshold}")
        print(f"Alert Threshold: {self.alert_threshold}")
        print(f"GPU: {self.use_gpu}")
        print("=" * 60)

    # ----------------------------------------------------
    # CAMERA CAPTURE THREAD
    # Continuously captures frames from the camera and pushes them 
    # into a queue for the detection thread to process.
    # ----------------------------------------------------

    def capture_frames(self):

        cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.detection_resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.detection_resolution[1])
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print("Camera not available")
            self.running = False
            return

        print("Capture thread started")

        while self.running:

            ret, frame = cap.read()

            if not ret:
                continue

            self.frame_count += 1

            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except:
                    pass

            self.frame_queue.put_nowait((frame, self.frame_count, time.time()))

        cap.release()
        print("Capture thread stopped")

    # ----------------------------------------------------
    # DETECTION THREAD
    # Continuously captures frames from the camera and pushes them
    # into a queue for the detection thread to process.
    # ----------------------------------------------------
    def detection_thread_func(self):

        print("Detection thread started")

        local_buffer = deque(maxlen=50)

        while self.running:

            try:

                frame_data = self.frame_queue.get(timeout=0.1)

                frame, frame_num, capture_time = frame_data

                # -------------------------
                # HUMAN DETECTION
                # -------------------------
                # This step detects if a human is present in the frame.
                #
                # We perform human detection first because weapons
                # are usually associated with a person holding them.
                #
                # If no person is detected we skip weapon detection
                # to reduce unnecessary computation and false alarms.

                human_detected = self.human_detector.detect(frame)

                boxes = []
                violent = False

                if human_detected:

                    # -------------------------
                    # WEAPON DETECTION
                    # -------------------------
                    # This step runs the YOLO weapon detector.
                    #
                    # The detector identifies objects such as:
                    # knife, scissors, gun, pistol, rifle etc.
                    #
                    # Output format:
                    # (x1, y1, x2, y2, class_name, confidence)

                    all_detections = self.weapon_detector.detect(frame)

                    if all_detections:

                        for det in all_detections:

                            if len(det) >= 6 and det[5] >= self.weapon_conf_threshold:
                                boxes.append(det)

                        if boxes:

                            local_buffer.append(frame)

                            if len(local_buffer) == self.sequence_length and frame_num % 25 == 0:
                                violent = self.detect_violence(list(local_buffer))

                                if violent:
                                    print(f"⚠️ VIOLENCE DETECTED at frame {frame_num}")

                display_frame = cv2.resize(frame, self.display_resolution)

                if boxes:
                    display_frame = self.draw_detections(display_frame, boxes, violent, frame_num, frame.shape)

                if self.display_queue.full():
                    try:
                        self.display_queue.get_nowait()
                    except:
                        pass

                self.display_queue.put_nowait((display_frame, boxes, violent, frame_num))

                if boxes:
                    self.process_alerts(boxes, violent, display_frame, frame_num)

            except queue.Empty:
                continue
            except Exception as e:
                print(f"Detection error: {e}")

        print("Detection thread stopped")

    # ----------------------------------------------------
    # ALERT PROCESSING
    # Main AI processing thread.
    # Performs human detection → weapon detection → violence analysis
    # and sends processed frames to display and alert systems.
    # ----------------------------------------------------
    def process_alerts(self, boxes, violent, frame, frame_num):

        current_time = time.time()

        for box in boxes:

            x1, y1, x2, y2, name, conf = box[:6]

            weapon_id = f"{name}_{int(x1/10)}_{int(y1/10)}"

            if weapon_id in self.detected_weapons:

                last_alert = self.detected_weapons[weapon_id]

                if current_time - last_alert < self.weapon_cooldown:
                    continue

            should_alert = False

            if violent:
                should_alert = True

            elif conf >= self.alert_threshold:
                should_alert = True

            if should_alert:

                print(f"⚠️ ALERT: {name} detected ({conf:.2f})")

                timestamp = time.strftime("%Y%m%d_%H%M%S")

                #cv2.imwrite(f"alert_{timestamp}.jpg", frame)

                threading.Thread(
                    target=self.alert.trigger,
                    args=(frame.copy(),),
                    daemon=True
                ).start()

                self.detected_weapons[weapon_id] = current_time

    # ----------------------------------------------------
    # VIOLENCE DETECTION
    # Generates alerts when a weapon or violent activity is detected.
    # Applies cooldown logic to prevent repeated alerts.
    # ----------------------------------------------------
    def detect_violence(self, frames):

        try:

            if len(frames) > 32:
                step = len(frames) // 32
                frames = frames[::step][:32]

            small_frames = []

            for f in frames:
                small_frames.append(cv2.resize(f, (112, 112)))

            frames_array = np.array(small_frames)

            frames_array = frames_array.transpose(3, 0, 1, 2)

            frames_tensor = torch.tensor(frames_array).float().unsqueeze(0)

            if self.use_gpu:
                frames_tensor = frames_tensor.cuda().half()

            with torch.no_grad():
                out = self.c3d_model(frames_tensor)

            if self.use_gpu:
                out = out.cpu()

            probs = torch.softmax(out, dim=1)

            violence_prob = probs[0][1].item()

            return violence_prob > self.violence_threshold

        except Exception as e:
            print(f"Violence detection error: {e}")
            return False

    # ----------------------------------------------------
    # DRAW DETECTIONS
    # Displays processed frames in real time with FPS
    # and detection information overlay.
    # ----------------------------------------------------
    def draw_detections(self, frame, boxes, violent, frame_num, original_shape):

        h, w = frame.shape[:2]
        orig_h, orig_w = original_shape[:2]

        scale_x = w / orig_w
        scale_y = h / orig_h

        for box in boxes:

            x1, y1, x2, y2, name, conf = box[:6]

            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)

            features = [conf, (x2-x1)/(y2-y1), violent*1.0, frame_num/1000]

            qscore = self.quantum_model.predict(features)

            if violent or conf > 0.8 or qscore > 0.8:
                color = (0, 0, 255)
                thickness = 3
                label = f"!!! {name.upper()} !!! {conf:.0%}"
            elif conf > 0.5:
                color = (0, 165, 255)
                thickness = 2
                label = f"{name} {conf:.0%}"
            else:
                color = (0, 255, 255)
                thickness = 1
                label = f"{name}? {conf:.0%}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)

            cv2.rectangle(frame, (x1, y1-text_h-10), (x1+text_w, y1), (0,0,0), -1)

            cv2.putText(frame,label,(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)

        return frame

    # ----------------------------------------------------
    # DISPLAY THREAD
    # Draws bounding boxes, labels, and threat indicators
    # for detected weapons on the display frame.
    # ----------------------------------------------------
    def display_thread_func(self):

        print("Display thread started")

        cv2.namedWindow("AI Surveillance", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("AI Surveillance", self.display_resolution[0], self.display_resolution[1])

        last_frame = None
        fps_counter = 0
        fps_start = time.time()

        while self.running:

            try:

                frame, boxes, violent, frame_num = self.display_queue.get(timeout=0.1)

                last_frame = frame

            except queue.Empty:

                if last_frame is None:
                    continue

                frame = last_frame.copy()

            fps_counter += 1

            if time.time() - fps_start >= 1.0:
                self.fps = fps_counter
                fps_counter = 0
                fps_start = time.time()

            cv2.putText(frame,f"FPS: {self.fps}",(10,30),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

            cv2.imshow("AI Surveillance", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

        cv2.destroyAllWindows()
        print("Display thread stopped")

    # ----------------------------------------------------
    # MAIN CONTROLLER
    # Displays processed frames in real time with FPS
    # and detection information overlay.
    # ----------------------------------------------------
    def run(self):

        self.running = True

        print("\n" + "=" * 60)
        print("STARTING SURVEILLANCE SYSTEM FOR VIOLENCE DETECTION")

        self.capture_thread = threading.Thread(target=self.capture_frames, daemon=True)
        self.detection_thread = threading.Thread(target=self.detection_thread_func, daemon=True)
        self.display_thread = threading.Thread(target=self.display_thread_func, daemon=True)

        self.capture_thread.start()
        self.detection_thread.start()
        self.display_thread.start()

        try:
            while self.running:
                time.sleep(1)

        except KeyboardInterrupt:
            self.running = False

        time.sleep(1)
        print("System shutdown complete")


if __name__ == "__main__":

    system = SurveillanceSystem()
    system.run()