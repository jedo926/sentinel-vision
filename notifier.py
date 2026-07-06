import cv2
import os
import time
import threading
from datetime import datetime
from typing import List, Tuple, Optional, Dict
import numpy as np
from supabase import create_client, Client
from config import Config
from logger import setup_logger
from constants import EVENT_STATUS_PENDING, DEFAULT_FPS
from detector import draw_detection_boxes


class ClipSaver:
    """Handles saving video clips from frame buffers"""

    def __init__(self, clips_dir: str = "clips"):
        self.logger = setup_logger("clip_saver")
        self.clips_dir = clips_dir
        os.makedirs(clips_dir, exist_ok=True)

    def save_clip(self, frames: List[Tuple[np.ndarray, float]], event_type: str, timestamp: float, detection_data: Optional[Dict] = None) -> str:
        """Save a list of frames as an MP4 clip"""
        # Generate filename with timestamp
        dt = datetime.fromtimestamp(timestamp)
        filename = f"{event_type}_{dt.strftime('%Y%m%d_%H%M%S')}.mp4"
        filepath = os.path.join(self.clips_dir, filename)

        if not frames:
            self.logger.warning(f"No frames to save for {filename}")
            return filename

        # Get frame dimensions from first frame
        height, width, _ = frames[0][0].shape

        # Set up video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = DEFAULT_FPS

        # Calculate actual FPS from frame timestamps if possible
        if len(frames) > 1:
            time_span = frames[-1][1] - frames[0][1]
            if time_span > 0:
                fps = len(frames) / time_span

        out = cv2.VideoWriter(filepath, fourcc, fps, (width, height))

        # Check if VideoWriter was initialized successfully
        if not out.isOpened():
            self.logger.error(f"Failed to initialize VideoWriter for {filepath}")
            return filename

        try:
            self.logger.info(f"Starting to write {len(frames)} frames to {filepath}")
            frames_written = 0

            for frame, _ in frames:
                # Apply detection boxes if we have detection data
                if detection_data:
                    frame = draw_detection_boxes(frame, detection_data)
                out.write(frame)
                frames_written += 1

            out.release()

            # Verify file was created and has size
            if os.path.exists(filepath):
                file_size = os.path.getsize(filepath)
                self.logger.info(f"Clip saved successfully: {filepath} ({frames_written} frames, {file_size} bytes)")
            else:
                self.logger.error(f"Clip file was not created: {filepath}")

            return filename

        except Exception as e:
            self.logger.error(f"Error saving clip {filepath}: {e}")
            out.release()
            return filename


class SupabaseNotifier:
    """Handles sending events to Supabase"""

    def __init__(self):
        self.logger = setup_logger("supabase_notifier")
        self.supabase: Optional[Client] = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize Supabase client"""
        try:
            if not Config.SUPABASE_URL or not Config.SUPABASE_API_KEY:
                self.logger.warning("Supabase credentials not configured")
                return

            self.supabase = create_client(Config.SUPABASE_URL, Config.SUPABASE_API_KEY)
            self.logger.info("Supabase client initialized successfully")

        except Exception as e:
            self.logger.error(f"Error initializing Supabase client: {e}")
            self.supabase = None

    def send_event(self, event_type: str, timestamp: float, clip_filename: str,
                   detection_data: Optional[Dict] = None) -> bool:
        """Send an event to the Supabase events table"""
        if not self.supabase:
            self.logger.warning("Supabase client not available, skipping event notification")
            return False

        try:
            # Create clip URL
            clip_url = f"http://{Config.HOST}:{Config.PORT}/clips/{clip_filename}"

            # Prepare event data
            event_data = {
                "event_type": event_type,
                "timestamp": datetime.fromtimestamp(timestamp).isoformat(),
                "clip_url": clip_url,
                "status": EVENT_STATUS_PENDING,
                "notes": ""
            }

            # Add detection metadata as notes if available
            if detection_data:
                notes = []
                if event_type == "phone" and "phone_detections" in detection_data:
                    phones = detection_data["phone_detections"]
                    notes.append(f"Phone detections: {len(phones)}")
                    for i, phone in enumerate(phones):
                        notes.append(f"Phone {i+1}: confidence={phone['confidence']:.2f}")

                elif event_type == "sleeping" and "sleep_status" in detection_data:
                    sleep = detection_data["sleep_status"]
                    notes.append(f"Sleep duration: {sleep['sleep_duration']:.1f}s")
                    notes.append(f"Eyes closed: {sleep['eyes_closed']}")
                    notes.append(f"Head down: {sleep['head_down']}")
                    notes.append(f"EAR: {sleep['ear']:.3f}")

                event_data["notes"] = " | ".join(notes)

            # Insert into Supabase
            result = self.supabase.table("events").insert(event_data).execute()

            if result.data:
                self.logger.info(f"Event sent to Supabase: {event_type} at {event_data['timestamp']}")
                return True
            else:
                self.logger.error(f"Failed to send event to Supabase: {result}")
                return False

        except Exception as e:
            self.logger.error(f"Error sending event to Supabase: {e}")
            return False


class EventNotifier:
    """Coordinates clip saving and event notifications"""

    def __init__(self):
        self.logger = setup_logger("event_notifier")
        self.clip_saver = ClipSaver(Config.CLIPS_DIR)
        self.supabase_notifier = SupabaseNotifier()
        self.processing_queue: List[Dict] = []
        self.queue_lock = threading.Lock()
        self.processing_thread: Optional[threading.Thread] = None
        self.is_running = False

    def start(self):
        """Start the background processing thread"""
        self.is_running = True
        self.processing_thread = threading.Thread(target=self._process_queue, daemon=True)
        self.processing_thread.start()
        self.logger.info("Event notifier started")

    def stop(self):
        """Stop the background processing thread"""
        self.is_running = False
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        self.logger.info("Event notifier stopped")

    def notify_event(self, event_type: str, timestamp: float, frames: List[Tuple[np.ndarray, float]],
                     detection_data: Optional[Dict] = None):
        """Queue an event for processing"""
        event_item = {
            'event_type': event_type,
            'timestamp': timestamp,
            'frames': frames,
            'detection_data': detection_data
        }

        with self.queue_lock:
            self.processing_queue.append(event_item)

        self.logger.info(f"Event queued for processing: {event_type} at {datetime.fromtimestamp(timestamp)}")

    def _process_queue(self):
        """Background thread to process events"""
        while self.is_running:
            try:
                # Get next event from queue
                event_item = None
                with self.queue_lock:
                    if self.processing_queue:
                        event_item = self.processing_queue.pop(0)

                if event_item:
                    self._process_event(event_item)

                # Short sleep to prevent busy waiting
                time.sleep(0.1)

            except Exception as e:
                self.logger.error(f"Error in event processing queue: {e}")
                time.sleep(1.0)

    def _process_event(self, event_item: Dict):
        """Process a single event"""
        try:
            event_type = event_item['event_type']
            timestamp = event_item['timestamp']
            frames = event_item['frames']
            detection_data = event_item.get('detection_data')

            self.logger.info(f"Processing event: {event_type} at {datetime.fromtimestamp(timestamp)}")

            # Save clip with detection boxes
            clip_filename = self.clip_saver.save_clip(frames, event_type, timestamp, detection_data)

            # Send to Supabase
            success = self.supabase_notifier.send_event(
                event_type, timestamp, clip_filename, detection_data
            )

            if success:
                self.logger.info(f"Event processed successfully: {clip_filename}")
            else:
                self.logger.warning(f"Failed to send event to Supabase for: {clip_filename}")

        except Exception as e:
            self.logger.error(f"Error processing event: {e}")

    def get_queue_size(self) -> int:
        """Get the current size of the processing queue"""
        with self.queue_lock:
            return len(self.processing_queue)