import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    # Supabase configuration
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_API_KEY: str = os.getenv("SUPABASE_API_KEY", "")

    # Video source configuration
    RTSP_URL: Optional[str] = os.getenv("RTSP_URL")  # e.g., "rtsp://camera_ip:554/stream"
    MP4_FILE: Optional[str] = os.getenv("MP4_FILE")  # Path to local MP4 file for testing

    # Detection parameters (override via .env)
    BUFFER_SECONDS: int = int(os.getenv("BUFFER_SECONDS", "10"))
    SLEEP_THRESHOLD_SECONDS: int = int(os.getenv("SLEEP_THRESHOLD_SECONDS", "6"))
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
    MOTION_THRESHOLD: int = int(os.getenv("MOTION_THRESHOLD", "300"))
    HEAD_DOWN_FRACTION: float = float(os.getenv("HEAD_DOWN_FRACTION", "0.7"))
    USE_FACE_DETECTION: bool = os.getenv("USE_FACE_DETECTION", "true").lower() == "true"
    SLEEP_FACELESS_EXTRA_SECONDS: int = int(os.getenv("SLEEP_FACELESS_EXTRA_SECONDS", "3"))

    # Server configuration
    HOST: str = "localhost"
    PORT: int = 8000

    # File paths
    CLIPS_DIR: str = "clips"
    YOLO_MODEL: str = "yolov8n.pt"  # Will be downloaded automatically

    @classmethod
    def validate(cls) -> bool:
        """Validate that required configuration is present"""
        if not cls.SUPABASE_URL or not cls.SUPABASE_API_KEY:
            print("Warning: Supabase credentials are not set. Event uploads will be skipped.")

        # Video source is optional - will default to webcam if not specified
        return True