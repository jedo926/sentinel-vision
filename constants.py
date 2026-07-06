"""Constants used throughout the CCTV detection system"""

# Detection constants
COCO_PHONE_CLASS_ID = 67  # COCO dataset class ID for cell phone
DEFAULT_FPS = 30  # Default video processing FPS
DEFAULT_CONFIDENCE_THRESHOLD = 0.4  # Default YOLO confidence threshold (lower for angles and partial visibility)

# Sleep detection constants
DEFAULT_MOTION_THRESHOLD = 150  # Motion pixels threshold for sleep detection (lower = more sensitive to stillness)
DEFAULT_HEAD_DOWN_FRACTION = 0.3  # Fraction of frame height for head position (very sensitive)
DEFAULT_SLEEP_THRESHOLD_SECONDS = 1  # Seconds of low motion to trigger sleep (very fast detection)
DEFAULT_SLEEP_FACELESS_EXTRA_SECONDS = 3  # Extra seconds when no face detected

# System constants
DEFAULT_BUFFER_SECONDS = 10  # Video buffer duration in seconds
DEFAULT_COOLDOWN_PERIOD = 30.0  # Seconds between similar events
PROCESSING_SLEEP_INTERVAL = 0.01  # Main loop sleep interval (very fast processing)

# File constants
DEFAULT_CLIPS_DIR = "clips"
DEFAULT_LOGS_DIR = "logs"
DEFAULT_YOLO_MODEL = "yolov8m.pt"  # Medium model for better long-range detection

# Server constants
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 8000

# Event types
EVENT_TYPE_PHONE = "phone"
EVENT_TYPE_SLEEPING = "sleeping"

# Event statuses
EVENT_STATUS_PENDING = "pending"
EVENT_STATUS_REVIEWED = "reviewed"
EVENT_STATUS_CONFIRMED = "confirmed"
EVENT_STATUS_FALSE_POSITIVE = "false_positive"