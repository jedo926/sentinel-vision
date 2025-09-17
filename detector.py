import cv2
import time
import numpy as np
from ultralytics import YOLO
from typing import Optional, Tuple, List, Dict
from config import Config


class PhoneDetector:
    """YOLOv8-based phone detection"""

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.5):
        self.model = YOLO(model_path)
        self.confidence = confidence

        # COCO class ID for cell phone is 67
        self.phone_class_id = 67

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Detect phones in the frame"""
        results = self.model(frame, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Check if detection is a phone and meets confidence threshold
                    if (int(box.cls) == self.phone_class_id and
                        float(box.conf) >= self.confidence):

                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf)

                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': confidence,
                            'class': 'phone'
                        })

        return detections


class SleepDetector:
    """Motion-based sleep detection - more reliable than face/eye detection"""

    def __init__(self, sleep_threshold_seconds: int = 5):
        self.sleep_threshold_seconds = Config.SLEEP_THRESHOLD_SECONDS
        self.sleep_start_time: Optional[float] = None
        self.is_sleeping = False

        # Motion detection for sleep analysis
        self.previous_frame = None
        self.motion_threshold = Config.MOTION_THRESHOLD
        self.low_motion_start_time: Optional[float] = None
        
        # Optional: Keep face detection as secondary indicator
        self.use_face_detection = Config.USE_FACE_DETECTION
        self.face_cascade = None
        self.eye_cascade = None
        
        if self.use_face_detection:
            try:
                self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
                print("Face detection enabled for sleep detection")
            except Exception as e:
                print(f"Face detection disabled: {e}")
                self.use_face_detection = False

    def _detect_motion(self, frame: np.ndarray) -> float:
        """Detect motion in the frame using frame differencing"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.previous_frame is None:
            self.previous_frame = gray
            return 0.0

        # Calculate frame difference
        frame_delta = cv2.absdiff(self.previous_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]

        # Calculate motion amount
        motion_pixels = cv2.countNonZero(thresh)

        # Update previous frame
        self.previous_frame = gray

        return motion_pixels

    def detect(self, frame: np.ndarray) -> Dict:
        """Detect sleep indicators using motion-based approach"""
        current_time = time.time()
        sleep_detected = False

        # Primary: Motion detection
        motion_amount = self._detect_motion(frame)
        low_motion = motion_amount < self.motion_threshold

        # Secondary: Face detection (if enabled)
        eyes_closed = False
        head_down = False
        avg_ear = 0.3
        face_detected = False

        if self.use_face_detection and self.face_cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
            
            if len(faces) > 0:
                face_detected = True
                face = max(faces, key=lambda x: x[2] * x[3])
                x, y, w, h = face
                
                # Eye detection
                face_gray = gray[y:y+h, x:x+w]
                eyes = []
                if self.eye_cascade is not None:
                    eyes = self.eye_cascade.detectMultiScale(face_gray, 1.1, 3, minSize=(10, 10))
                
                eyes_closed = len(eyes) < 2
                
                # Head position
                face_center_y = y + h/2
                frame_height = frame.shape[0]
                head_down = face_center_y > frame_height * Config.HEAD_DOWN_FRACTION
                
                avg_ear = 0.1 if eyes_closed else 0.3

        # Sleep detection logic (Hybrid):
        # - Base requirement: sustained low motion
        # - If face detected: allow shorter duration when eyes closed or head down
        # - If no face detected: require longer duration (faceless cushion)
        if low_motion:
            if self.sleep_start_time is None:
                self.sleep_start_time = current_time
                face_info = f", face={face_detected}, eyes_closed={eyes_closed}, head_down={head_down}" if self.use_face_detection else ""
                print(f"Low motion detected: {motion_amount:.0f} pixels{face_info}")
            else:
                elapsed = current_time - self.sleep_start_time
                required = self.sleep_threshold_seconds
                if self.use_face_detection:
                    if face_detected and (eyes_closed or head_down):
                        required = max(2, self.sleep_threshold_seconds - 2)  # faster confirm with strong cues
                    elif not face_detected:
                        required = self.sleep_threshold_seconds + Config.SLEEP_FACELESS_EXTRA_SECONDS

                if elapsed >= required:
                    sleep_detected = True
                    self.is_sleeping = True
                    print(f"SLEEP DETECTED! Duration: {elapsed:.1f}s (required {required:.1f}s), motion: {motion_amount:.0f}")
        else:
            if self.sleep_start_time is not None:
                print(f"Motion resumed after {current_time - self.sleep_start_time:.1f}s")
            self.sleep_start_time = None
            self.is_sleeping = False

        return {
            'sleep_detected': sleep_detected,
            'eyes_closed': eyes_closed,
            'head_down': head_down,
            'ear': avg_ear,
            'head_pose': {'pitch': -15 if head_down else 0, 'yaw': 0, 'roll': 0},
            'sleep_duration': (current_time - self.sleep_start_time) if self.sleep_start_time else 0,
            'motion_amount': motion_amount,
            'low_motion': low_motion,
            'face_detected': face_detected
        }


class BehaviorDetector:
    """Combined detector for unwanted behaviors"""

    def __init__(self):
        self.phone_detector = PhoneDetector(
            model_path=Config.YOLO_MODEL,
            confidence=Config.CONFIDENCE_THRESHOLD
        )
        self.sleep_detector = SleepDetector(
            sleep_threshold_seconds=Config.SLEEP_THRESHOLD_SECONDS
        )

    def detect(self, frame: np.ndarray) -> Dict:
        """Run all detections on the frame"""
        if frame is None:
            return {
                'phone_detections': [],
                'sleep_status': {
                    'sleep_detected': False,
                    'eyes_closed': False,
                    'head_down': False,
                    'ear': 0.0,
                    'head_pose': {'pitch': 0, 'yaw': 0, 'roll': 0},
                    'sleep_duration': 0
                },
                'event_detected': False,
                'event_type': None
            }

        # Run phone detection
        phone_detections = self.phone_detector.detect(frame)

        # Run sleep detection
        sleep_status = self.sleep_detector.detect(frame)

        # Determine if any event was detected
        event_detected = len(phone_detections) > 0 or sleep_status['sleep_detected']
        event_type = None

        if len(phone_detections) > 0:
            event_type = 'phone'
        elif sleep_status['sleep_detected']:
            event_type = 'sleeping'

        return {
            'phone_detections': phone_detections,
            'sleep_status': sleep_status,
            'event_detected': event_detected,
            'event_type': event_type
        }