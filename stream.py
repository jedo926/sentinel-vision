import cv2
import time
import threading
from collections import deque
from typing import Optional, Tuple, Deque
import numpy as np
from config import Config
from logger import setup_logger
from constants import DEFAULT_FPS


class VideoBuffer:
    """Thread-safe circular buffer to store video frames"""

    def __init__(self, buffer_seconds: int, fps: int = 30):
        self.buffer_seconds = buffer_seconds
        self.fps = fps
        self.max_frames = buffer_seconds * fps
        self.frames: Deque[Tuple[np.ndarray, float]] = deque(maxlen=self.max_frames)
        self.lock = threading.Lock()

    def add_frame(self, frame: np.ndarray, timestamp: float):
        """Add a frame to the buffer with timestamp"""
        with self.lock:
            self.frames.append((frame.copy(), timestamp))

    def get_buffer_frames(self) -> list:
        """Get all frames currently in the buffer"""
        with self.lock:
            return list(self.frames)

    def clear(self):
        """Clear the buffer"""
        with self.lock:
            self.frames.clear()


class VideoStream:
    """Handles video capture from RTSP stream or MP4 file"""

    def __init__(self, source: str, buffer_seconds: int = 10):
        self.source = source
        self.logger = setup_logger(f"video_stream_{source}")
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = DEFAULT_FPS
        self.is_running = False
        self.thread: Optional[threading.Thread] = None

        # Video buffer
        self.buffer = VideoBuffer(buffer_seconds, self.fps)

        # Current frame (latest frame for detection)
        self.current_frame: Optional[np.ndarray] = None
        self.current_timestamp: float = 0.0
        self.frame_lock = threading.Lock()

    def start(self) -> bool:
        """Start the video stream"""
        try:
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                self.logger.error(f"Could not open video source: {self.source}")
                return False

            # Get actual FPS from video source
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            if actual_fps > 0:
                self.fps = int(actual_fps)

            self.logger.info(f"Video stream opened: {self.source} (FPS: {self.fps})")

            self.is_running = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()

            return True

        except Exception as e:
            self.logger.error(f"Error starting video stream: {e}")
            return False

    def stop(self):
        """Stop the video stream"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        self.logger.info("Video stream stopped")

    def _capture_loop(self):
        """Main capture loop running in separate thread"""
        frame_interval = 1.0 / self.fps

        while self.is_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.logger.warning("Failed to read frame, attempting to reconnect...")
                time.sleep(1.0)
                continue

            timestamp = time.time()

            # Update current frame for detection
            with self.frame_lock:
                self.current_frame = frame.copy()
                self.current_timestamp = timestamp

            # Add frame to buffer
            self.buffer.add_frame(frame, timestamp)

            # Control frame rate
            time.sleep(frame_interval)

    def get_current_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """Get the most recent frame for detection"""
        with self.frame_lock:
            if self.current_frame is not None:
                return self.current_frame.copy(), self.current_timestamp
            return None, 0.0

    def get_buffer_clip(self) -> list:
        """Get the current buffer as a list of frames for saving"""
        return self.buffer.get_buffer_frames()

    def is_alive(self) -> bool:
        """Check if the stream is alive and running"""
        return self.is_running and self.thread and self.thread.is_alive()


def create_video_stream() -> Optional[VideoStream]:
    """Factory function to create a video stream based on configuration"""
    source = None

    logger = setup_logger("stream_factory")

    if Config.RTSP_URL:
        source = Config.RTSP_URL
        logger.info(f"Using RTSP stream: {source}")
    elif Config.MP4_FILE:
        source = Config.MP4_FILE
        logger.info(f"Using MP4 file: {source}")
    else:
        # Fallback to webcam (camera index 0)
        source = 0
        logger.info(f"No video source configured, using default webcam (camera 0)")

    stream = VideoStream(source, Config.BUFFER_SECONDS)
    if stream.start():
        return stream
    else:
        return None