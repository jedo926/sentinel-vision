import asyncio
import signal
import sys
import time
import threading
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from config import Config
from stream import create_video_stream, VideoStream
from detector import BehaviorDetector
from notifier import EventNotifier
from logger import setup_logger
from constants import DEFAULT_COOLDOWN_PERIOD, PROCESSING_SLEEP_INTERVAL


class CCTVMonitor:
    """Main CCTV monitoring system"""

    def __init__(self):
        self.logger = setup_logger("cctv_monitor")
        self.video_stream: Optional[VideoStream] = None
        self.behavior_detector = BehaviorDetector()
        self.event_notifier = EventNotifier()
        self.is_running = False
        self.monitoring_thread: Optional[threading.Thread] = None

        # Event detection state
        self.last_event_time = 0.0
        self.cooldown_period = DEFAULT_COOLDOWN_PERIOD

    def start(self):
        """Start the monitoring system"""
        self.logger.info("Starting CCTV monitoring system...")

        # Validate configuration
        if not Config.validate():
            self.logger.error("Configuration validation failed. Please check your environment variables.")
            return False

        # Start video stream
        self.video_stream = create_video_stream()
        if not self.video_stream:
            self.logger.error("Failed to start video stream")
            return False

        # Start event notifier
        self.event_notifier.start()

        # Start monitoring loop
        self.is_running = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitoring_thread.start()

        self.logger.info("CCTV monitoring system started successfully")
        return True

    def stop(self):
        """Stop the monitoring system"""
        self.logger.info("Stopping CCTV monitoring system...")

        self.is_running = False

        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5.0)

        if self.video_stream:
            self.video_stream.stop()

        self.event_notifier.stop()

        self.logger.info("CCTV monitoring system stopped")

    def _monitoring_loop(self):
        """Main monitoring loop"""
        self.logger.info("Starting monitoring loop...")

        while self.is_running:
            try:
                if not self.video_stream or not self.video_stream.is_alive():
                    self.logger.warning("Video stream is not alive, attempting to restart...")
                    time.sleep(5.0)
                    continue

                # Get current frame
                frame, timestamp = self.video_stream.get_current_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue

                # Run behavior detection
                detection_results = self.behavior_detector.detect(frame)

                # Check if an event was detected
                if detection_results['event_detected']:
                    self._handle_event(detection_results, timestamp)

                # Control loop frequency
                time.sleep(PROCESSING_SLEEP_INTERVAL)

            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(1.0)

    def _handle_event(self, detection_results: dict, timestamp: float):
        """Handle detected events"""
        event_type = detection_results['event_type']
        current_time = time.time()

        # Implement cooldown to prevent spam
        if current_time - self.last_event_time < self.cooldown_period:
            return

        self.logger.info(f"Event detected: {event_type} at {timestamp}")

        # Get buffer frames for clip
        buffer_frames = self.video_stream.get_buffer_clip()

        if buffer_frames:
            # Queue event for processing
            self.event_notifier.notify_event(
                event_type=event_type,
                timestamp=timestamp,
                frames=buffer_frames,
                detection_data=detection_results
            )

            self.last_event_time = current_time
        else:
            self.logger.warning("No buffer frames available for event")

    def get_status(self) -> dict:
        """Get system status"""
        return {
            "is_running": self.is_running,
            "video_stream_alive": self.video_stream.is_alive() if self.video_stream else False,
            "event_queue_size": self.event_notifier.get_queue_size(),
            "last_event_time": self.last_event_time
        }


# Global monitor instance
monitor = CCTVMonitor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown"""
    logger = setup_logger("fastapi")

    # Startup
    logger.info("Starting CCTV Monitor...")
    success = monitor.start()
    if not success:
        logger.error("Failed to start monitor, exiting...")
        sys.exit(1)

    yield

    # Shutdown
    logger.info("Shutting down CCTV Monitor...")
    monitor.stop()


# FastAPI application
app = FastAPI(
    title="CCTV Behavior Monitor",
    description="CCTV monitoring system with behavior detection and clip serving",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware to allow dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your dashboard domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve clips directory as static files
app.mount("/clips", StaticFiles(directory=Config.CLIPS_DIR), name="clips")


@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "CCTV Behavior Monitor is running"}


@app.get("/status")
async def get_status():
    """Get system status"""
    return monitor.get_status()


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    status = monitor.get_status()
    if status["is_running"] and status["video_stream_alive"]:
        return {"status": "healthy"}
    else:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "details": status}
        )


def signal_handler(signum, frame):
    """Handle shutdown signals"""
    logger = setup_logger("signal_handler")
    logger.info(f"Received signal {signum}, shutting down gracefully...")
    monitor.stop()
    sys.exit(0)


def main():
    """Main entry point"""
    logger = setup_logger("main")

    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    logger.info("=" * 50)
    logger.info("CCTV Behavior Detection System")
    logger.info("=" * 50)
    logger.info(f"Configuration:")
    logger.info(f"  Video Source: {Config.RTSP_URL or Config.MP4_FILE}")
    logger.info(f"  Buffer Duration: {Config.BUFFER_SECONDS} seconds")
    logger.info(f"  Sleep Threshold: {Config.SLEEP_THRESHOLD_SECONDS} seconds")
    logger.info(f"  Server: http://{Config.HOST}:{Config.PORT}")
    logger.info(f"  Clips Directory: {Config.CLIPS_DIR}")
    logger.info("=" * 50)

    # Start FastAPI server
    try:
        uvicorn.run(
            app,
            host=Config.HOST,
            port=Config.PORT,
            log_level="info"
        )
    except KeyboardInterrupt:
        logger.info("Shutdown requested by user")
    except Exception as e:
        logger.error(f"Error starting server: {e}")
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()