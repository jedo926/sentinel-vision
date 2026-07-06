# CCTV Behavior Detection System

A Python-based CCTV monitoring system that detects unwanted behaviors (phone usage and sleeping) using computer vision and reports events to a Supabase backend.

## Features

- **Real-time Video Processing**: Supports RTSP streams and MP4 files
- **Behavior Detection**:
  - Phone usage detection using YOLOv8
  - Sleep detection using MediaPipe FaceMesh (closed eyes + head pose)
- **Video Buffer**: Maintains 10-second rolling buffer for event clips
- **Automatic Clip Saving**: Saves MP4 clips when events are detected
- **FastAPI Server**: Serves clips via HTTP endpoints
- **Supabase Integration**: Automatically logs events to database
- **Modular Architecture**: Easy to extend with additional detectors

## System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Video Stream  │───▶│   Detector      │───▶│   Notifier      │
│   (stream.py)   │    │  (detector.py)  │    │ (notifier.py)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
   RTSP/MP4 Input      YOLOv8 + MediaPipe        Clip Saving +
                       Phone + Sleep             Supabase API
                       Detection
```

## Installation

1. **Clone and setup**:
   ```bash
   cd "cctv detector"
   pip install -r requirements.txt
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

3. **Setup Supabase database**:
   - Create a new Supabase project
   - Run the SQL in `setup_supabase.sql` in your Supabase SQL Editor
   - Get your project URL and API key from Settings > API

## Configuration

Set these environment variables in your `.env` file:

### Required
- `SUPABASE_URL`: Your Supabase project URL
- `SUPABASE_API_KEY`: Your Supabase anon key
- `RTSP_URL`: RTSP stream URL (e.g., `rtsp://192.168.1.100:554/stream`)
- `MP4_FILE`: Path to MP4 file for testing (alternative to RTSP_URL)

### Optional
- `BUFFER_SECONDS`: Buffer duration in seconds (default: 10)
- `SLEEP_THRESHOLD_SECONDS`: Sleep detection threshold (default: 5)
- `CONFIDENCE_THRESHOLD`: Detection confidence threshold (default: 0.5)
- `HOST`: Server host (default: localhost)
- `PORT`: Server port (default: 8000)

## Usage

### Start the system:
```bash
python main.py
```

### Testing with MP4 file:
```bash
export MP4_FILE="/path/to/your/test/video.mp4"
python main.py
```

### API Endpoints:
- `GET /`: System information
- `GET /status`: Current system status
- `GET /health`: Health check
- `GET /clips/<filename>.mp4`: Access saved clips

### Example clip URL:
```
http://localhost:8000/clips/phone_20241217_143022.mp4
```

## Detection Details

### Phone Detection
- Uses YOLOv8 to detect "cell phone" class (COCO class ID 67)
- Configurable confidence threshold
- Draws bounding boxes around detected phones

### Sleep Detection
- Uses MediaPipe FaceMesh for facial landmark detection
- Monitors Eye Aspect Ratio (EAR) for closed eyes
- Calculates head pose to detect head tilting down
- Triggers after sustained detection (default: 5 seconds)

## Database Schema

The `events` table in Supabase contains:
- `id`: Auto-incrementing primary key
- `event_type`: 'phone' or 'sleeping'
- `timestamp`: ISO datetime of detection
- `clip_url`: URL to the saved video clip
- `status`: 'pending', 'reviewed', 'confirmed', or 'false_positive'
- `notes`: Additional detection metadata

## Project Structure

```
cctv detector/
├── main.py              # Main application entry point
├── config.py            # Configuration management
├── stream.py            # Video stream handling
├── detector.py          # Behavior detection (YOLOv8 + MediaPipe)
├── notifier.py          # Clip saving + Supabase integration
├── requirements.txt     # Python dependencies
├── setup_supabase.sql   # Database setup script
├── .env.example         # Environment variables template
├── README.md            # This file
└── clips/               # Directory for saved video clips
```

## Extending the System

### Adding New Detectors
1. Add detection logic to `BehaviorDetector` class in `detector.py`
2. Update the event types in configuration
3. Modify the database schema if needed

### Multiple Cameras
- Create multiple `VideoStream` instances
- Run separate detection loops
- Use camera ID in clip filenames and event data

### Custom Alerts
- Extend the `SupabaseNotifier` class
- Add email/SMS notification providers
- Implement custom webhook endpoints

## Troubleshooting

### Video Stream Issues
- Check RTSP URL format and camera accessibility
- Verify network connectivity to IP cameras
- Test with MP4 file first to isolate stream issues

### Detection Issues
- Adjust confidence thresholds
- Check lighting conditions
- Verify face visibility for sleep detection

### Supabase Issues
- Verify URL and API key in environment variables
- Check network connectivity
- Review Supabase logs for API errors

## Performance Notes

- Default processing runs at 10 FPS to balance accuracy and performance
- YOLOv8n (nano) model provides good balance of speed and accuracy
- Buffer size affects memory usage (10 seconds ≈ 300 frames)
- Consider GPU acceleration for higher resolution streams

## Security Considerations

- Store Supabase credentials securely
- Use Row Level Security policies in Supabase
- Consider HTTPS for production deployments
- Implement authentication for clip access if needed
to start use (bash "/Users/jedo/Desktop/projects/cctv detector/start_all.sh")