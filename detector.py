"""
Rebuilt CCTV Detection System
- Simple, reliable phone detection with YOLO
- Mediapipe FaceMesh for accurate sleep detection
- Minimal false positives
"""

import cv2
import time
import numpy as np
from ultralytics import YOLO
from typing import List, Dict
from config import Config
from logger import setup_logger
from constants import COCO_PHONE_CLASS_ID

# Try to import mediapipe, fall back to OpenCV if not available
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("Mediapipe not available, using OpenCV fallback")


def draw_detection_boxes(frame: np.ndarray, detection_results: Dict) -> np.ndarray:
    """Draw bounding boxes on frame for detections"""
    frame_with_boxes = frame.copy()

    # Draw phone detection boxes (green)
    phone_detections = detection_results.get('phone_detections', [])
    for detection in phone_detections:
        bbox = detection['bbox']
        confidence = detection['confidence']
        x1, y1, x2, y2 = bbox

        # Draw green rectangle for phone
        cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Add label
        label = f"Phone {confidence:.2f}"
        cv2.putText(frame_with_boxes, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Draw sleep detection
    sleep_status = detection_results.get('sleep_status', {})
    if sleep_status.get('sleep_detected', False):
        # Add sleep detected label
        cv2.putText(frame_with_boxes, "SLEEP DETECTED", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Draw red border around entire frame
        height, width = frame_with_boxes.shape[:2]
        cv2.rectangle(frame_with_boxes, (5, 5), (width-5, height-5), (0, 0, 255), 3)

    return frame_with_boxes


class SimplePhoneDetector:
    """Flexible phone detection for real-world usage (angles, partial visibility)"""

    def __init__(self, model_path: str = "yolov8m.pt", confidence: float = 0.4):
        self.logger = setup_logger("phone_detector")
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.phone_class_id = COCO_PHONE_CLASS_ID

        # More lenient temporal filtering for real-world usage
        self.detection_history = []
        self.history_size = 5  # Look at more frames
        self.min_detections = 2  # Only need 2 out of 5 frames (40%)
        self.last_trigger_time = 0
        self.cooldown_seconds = 2  # Shorter cooldown

        self.logger.info(f"Flexible phone detector initialized (conf: {confidence}, requires {self.min_detections}/{self.history_size} frames)")

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Flexible phone detection for angles and partial visibility"""
        current_time = time.time()
        results = self.model(frame, verbose=False)
        detections = []

        # Get ALL potential phone detections (lower threshold)
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls)
                    confidence = float(box.conf)

                    if class_id == self.phone_class_id and confidence >= self.confidence:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                        # Very lenient size filter for partial visibility
                        width = x2 - x1
                        height = y2 - y1
                        area = width * height

                        if area > 50:  # Much smaller minimum for angled/partial phones
                            detections.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': confidence,
                                'class': 'phone',
                                'area': area
                            })

        # Debug logging for detection analysis
        if len(detections) > 0:
            confidences = [d['confidence'] for d in detections]
            areas = [d['area'] for d in detections]
            self.logger.debug(f"Phone candidates: {len(detections)}, conf: {min(confidences):.2f}-{max(confidences):.2f}, areas: {min(areas)}-{max(areas)}")

        # Flexible temporal filter - only need 2 out of 5 frames
        has_phone = len(detections) > 0
        self.detection_history.append(has_phone)

        if len(self.detection_history) > self.history_size:
            self.detection_history.pop(0)

        # More lenient requirement: 2 out of 5 frames
        if len(self.detection_history) >= self.min_detections:
            recent_detections = sum(self.detection_history[-self.history_size:])

            if recent_detections >= self.min_detections:
                if current_time - self.last_trigger_time >= self.cooldown_seconds:
                    self.last_trigger_time = current_time
                    self.logger.info(f"PHONE DETECTED: {len(detections)} phones ({recent_detections}/{len(self.detection_history)} recent frames)")
                    return detections

        return []


class MediapipeSleepDetector:
    """Mediapipe FaceMesh-based sleep detection"""

    def __init__(self):
        self.logger = setup_logger("sleep_detector")

        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("Mediapipe is required for sleep detection")

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Eye landmarks for EAR calculation
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

        # Sleep detection state
        self.sleep_start_time = None
        self.sleep_threshold = 3.0  # 3 seconds of eyes closed
        self.ear_threshold = 0.21   # Eye aspect ratio threshold

        self.logger.info("Mediapipe sleep detector initialized")

    def calculate_ear(self, landmarks, eye_indices):
        """Calculate Eye Aspect Ratio"""
        # Get eye landmark coordinates
        eye_points = []
        for idx in eye_indices:
            x = landmarks[idx].x
            y = landmarks[idx].y
            eye_points.append([x, y])

        eye_points = np.array(eye_points)

        # Calculate EAR using simplified method
        # Vertical distances
        v1 = np.linalg.norm(eye_points[1] - eye_points[5])
        v2 = np.linalg.norm(eye_points[2] - eye_points[4])

        # Horizontal distance
        h = np.linalg.norm(eye_points[0] - eye_points[3])

        # EAR calculation
        if h > 0:
            ear = (v1 + v2) / (2.0 * h)
        else:
            ear = 0.0

        return ear

    def detect(self, frame: np.ndarray) -> Dict:
        """Detect sleep using Mediapipe FaceMesh"""
        current_time = time.time()
        sleep_detected = False
        eyes_closed = False
        avg_ear = 0.3

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]

            # Calculate EAR for both eyes
            left_ear = self.calculate_ear(face_landmarks.landmark, self.LEFT_EYE)
            right_ear = self.calculate_ear(face_landmarks.landmark, self.RIGHT_EYE)
            avg_ear = (left_ear + right_ear) / 2.0

            # Check if eyes are closed
            eyes_closed = avg_ear < self.ear_threshold

            if eyes_closed:
                if self.sleep_start_time is None:
                    self.sleep_start_time = current_time
                    self.logger.info(f"Eyes closed detected, starting sleep timer (EAR: {avg_ear:.3f})")
                else:
                    elapsed = current_time - self.sleep_start_time
                    if elapsed >= self.sleep_threshold:
                        sleep_detected = True
                        self.logger.info(f"SLEEP DETECTED! Duration: {elapsed:.1f}s, EAR: {avg_ear:.3f}")
            else:
                # Eyes are open, reset timer
                if self.sleep_start_time is not None:
                    self.logger.info(f"Eyes opened, resetting sleep timer (EAR: {avg_ear:.3f})")
                self.sleep_start_time = None
        else:
            # No face detected, reset timer
            if self.sleep_start_time is not None:
                self.logger.info("No face detected, resetting sleep timer")
            self.sleep_start_time = None

        return {
            'sleep_detected': sleep_detected,
            'eyes_closed': eyes_closed,
            'ear': avg_ear,
            'face_detected': results.multi_face_landmarks is not None,
            'sleep_duration': (current_time - self.sleep_start_time) if self.sleep_start_time else 0
        }


class FallbackSleepDetector:
    """Stable motion-based sleep detector with temporal smoothing"""

    def __init__(self):
        self.logger = setup_logger("fallback_sleep_detector")
        self.logger.info("Using stable motion-based sleep detector")

        # Motion-based sleep detection with high sensitivity for real sleep
        self.previous_frame = None
        self.sleep_start_time = None
        self.sleep_threshold = 3.0  # 3 seconds - very fast detection
        self.motion_threshold = 50   # Much lower threshold - catches subtle breathing/micro-movements

        # Very lenient temporal smoothing for natural sleep patterns
        self.motion_history = []
        self.history_size = 6   # Track last 6 frames (shorter window)
        self.low_motion_required = 4  # Need 4/6 frames with low motion (66.7%)

    def detect(self, frame: np.ndarray) -> Dict:
        """Simple motion-based sleep detection"""
        current_time = time.time()
        sleep_detected = False
        motion_amount = 0

        # Convert to grayscale and blur
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.previous_frame is None:
            self.previous_frame = gray
            return {
                'sleep_detected': False,
                'eyes_closed': False,
                'ear': 0.3,
                'face_detected': False,
                'sleep_duration': 0
            }

        # Calculate frame difference
        frame_delta = cv2.absdiff(self.previous_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        # Count motion pixels
        motion_amount = cv2.countNonZero(thresh)

        # Update previous frame
        self.previous_frame = gray

        # Add motion to history for temporal smoothing
        is_low_motion = motion_amount < self.motion_threshold
        self.motion_history.append(is_low_motion)

        # Keep history manageable
        if len(self.motion_history) > self.history_size:
            self.motion_history.pop(0)

        # Only trigger sleep detection if we have sustained low motion
        if len(self.motion_history) >= self.low_motion_required:
            recent_low_motion = sum(self.motion_history[-self.low_motion_required:])

            # Need consistent low motion (4 out of 6 frames - very lenient)
            if recent_low_motion >= self.low_motion_required:
                if self.sleep_start_time is None:
                    self.sleep_start_time = current_time
                    self.logger.info(f"Sleep detection started: {motion_amount} pixels ({recent_low_motion}/{self.low_motion_required} frames still, threshold: {self.motion_threshold})")
                else:
                    elapsed = current_time - self.sleep_start_time
                    self.logger.info(f"Sleep timer: {elapsed:.1f}s/{self.sleep_threshold:.1f}s (motion: {motion_amount} < {self.motion_threshold})")
                    if elapsed >= self.sleep_threshold:
                        sleep_detected = True
                        self.logger.info(f"SLEEP DETECTED! Still for {elapsed:.1f}s (motion: {motion_amount}, {recent_low_motion}/{self.low_motion_required} frames)")
            else:
                # Not enough sustained low motion - reset
                if self.sleep_start_time is not None:
                    self.logger.info(f"Sleep reset: motion detected ({recent_low_motion}/{self.low_motion_required} low motion frames, current: {motion_amount})")
                self.sleep_start_time = None
        else:
            # Building history - no action yet
            if len(self.motion_history) % 5 == 0:  # Log every 5 frames
                self.logger.debug(f"Building motion history: {len(self.motion_history)}/{self.low_motion_required} frames")

        return {
            'sleep_detected': sleep_detected,
            'eyes_closed': motion_amount < self.motion_threshold,  # Approximate
            'ear': 0.3,
            'face_detected': True,  # Assume face is present for simplicity
            'sleep_duration': (current_time - self.sleep_start_time) if self.sleep_start_time else 0
        }


class BehaviorDetector:
    """Main behavior detection coordinator"""

    def __init__(self):
        self.logger = setup_logger("behavior_detector")

        # Initialize phone detector
        self.phone_detector = SimplePhoneDetector(
            model_path=Config.YOLO_MODEL,
            confidence=Config.CONFIDENCE_THRESHOLD
        )

        # Initialize sleep detector (Mediapipe or fallback)
        if MEDIAPIPE_AVAILABLE:
            try:
                self.sleep_detector = MediapipeSleepDetector()
            except Exception as e:
                self.logger.warning(f"Failed to initialize Mediapipe detector: {e}")
                self.sleep_detector = FallbackSleepDetector()
        else:
            self.sleep_detector = FallbackSleepDetector()

        self.logger.info("Behavior detector initialized")

    def detect(self, frame: np.ndarray) -> Dict:
        """Run all detections on the frame"""
        if frame is None:
            return {
                'phone_detections': [],
                'sleep_status': {
                    'sleep_detected': False,
                    'eyes_closed': False,
                    'ear': 0.0,
                    'face_detected': False,
                    'sleep_duration': 0
                },
                'event_detected': False,
                'event_type': None
            }

        # Run detections
        phone_detections = self.phone_detector.detect(frame)
        sleep_status = self.sleep_detector.detect(frame)

        # Determine event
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