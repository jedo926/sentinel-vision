import os
from typing import Optional
from dotenv import load_dotenv
from constants import *

load_dotenv()

class Config:
    # Supabase configuration
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_API_KEY: str = os.getenv("SUPABASE_API_KEY", "")

    # Video source configuration
    RTSP_URL: Optional[str] = os.getenv("RTSP_URL")
    MP4_FILE: Optional[str] = os.getenv("MP4_FILE")

    # Detection parameters
    BUFFER_SECONDS: int = int(os.getenv("BUFFER_SECONDS", str(DEFAULT_BUFFER_SECONDS)))
    SLEEP_THRESHOLD_SECONDS: int = int(os.getenv("SLEEP_THRESHOLD_SECONDS", str(DEFAULT_SLEEP_THRESHOLD_SECONDS)))
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", str(DEFAULT_CONFIDENCE_THRESHOLD)))
    MOTION_THRESHOLD: int = int(os.getenv("MOTION_THRESHOLD", str(DEFAULT_MOTION_THRESHOLD)))
    HEAD_DOWN_FRACTION: float = float(os.getenv("HEAD_DOWN_FRACTION", str(DEFAULT_HEAD_DOWN_FRACTION)))
    USE_FACE_DETECTION: bool = os.getenv("USE_FACE_DETECTION", "true").lower() == "true"
    SLEEP_FACELESS_EXTRA_SECONDS: int = int(os.getenv("SLEEP_FACELESS_EXTRA_SECONDS", str(DEFAULT_SLEEP_FACELESS_EXTRA_SECONDS)))

    # Server configuration
    HOST: str = os.getenv("HOST", DEFAULT_HOST)
    PORT: int = int(os.getenv("PORT", str(DEFAULT_PORT)))

    # File paths
    CLIPS_DIR: str = DEFAULT_CLIPS_DIR
    YOLO_MODEL: str = DEFAULT_YOLO_MODEL

    @classmethod
    def validate(cls) -> bool:
        """Validate that required configuration is present"""
        if not cls.SUPABASE_URL or not cls.SUPABASE_API_KEY:
            print("Warning: Supabase credentials are not set. Event uploads will be skipped.")

        # Video source is optional - will default to webcam if not specified
        return True