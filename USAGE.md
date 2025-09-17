# CCTV System Usage Guide

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up Supabase**:
   - Create a Supabase project at https://supabase.com
   - Run the SQL in `setup_supabase.sql` in your SQL Editor
   - Get your project URL and API key from Settings > API

3. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your settings
   ```

4. **Run the system**:
   ```bash
   python3 main.py
   ```

## Configuration Options

### Required Environment Variables

```bash
# Supabase credentials
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_API_KEY=your_anon_key

# Video source (choose ONE)
RTSP_URL=rtsp://192.168.1.100:554/stream  # For IP camera
MP4_FILE=/path/to/test/video.mp4          # For testing with file
```

### Optional Settings

```bash
BUFFER_SECONDS=10              # Video buffer duration
SLEEP_THRESHOLD_SECONDS=5      # Sleep detection threshold
CONFIDENCE_THRESHOLD=0.5       # YOLO detection confidence
HOST=localhost                 # Server host
PORT=8000                     # Server port
```

## Testing the System

Run the test script to verify everything works:
```bash
python3 test_system.py
```

## API Endpoints

### System Status
- `GET /` - Basic system info
- `GET /status` - Current system status
- `GET /health` - Health check

### Video Clips
- `GET /clips/<filename>.mp4` - Access saved clips

Example: `http://localhost:8000/clips/phone_20241217_143022.mp4`

## Detection Behavior

### Phone Detection
- Uses YOLOv8 to detect cell phones in video frames
- Saves 10-second clips when phones are detected
- Configurable confidence threshold

### Sleep Detection
- Combines multiple indicators:
  - Face detection (OpenCV Haar cascades)
  - Eye detection (fewer than 2 eyes = closed eyes)
  - Head position (face in lower part of frame = head down)
  - Motion analysis (low motion indicates stillness)
- Triggers after 5 seconds of sustained indicators

## Event Processing

1. **Detection** → Behavior detector analyzes each frame
2. **Buffering** → System maintains 10-second rolling buffer
3. **Event** → When behavior detected, buffer is saved as clip
4. **Notification** → Event details sent to Supabase
5. **Cooldown** → 30-second cooldown prevents duplicate events

## Troubleshooting

### Common Issues

**ImportError**: Missing packages
```bash
pip install -r requirements.txt
```

**RTSP Connection Failed**: Check camera URL and network
```bash
# Test with VLC or similar player first
vlc rtsp://192.168.1.100:554/stream
```

**Supabase Connection Failed**: Check credentials
```bash
# Verify in browser
https://your-project.supabase.co/rest/v1/
```

**No Detections**: Adjust thresholds
```bash
export CONFIDENCE_THRESHOLD=0.3  # Lower = more sensitive
export SLEEP_THRESHOLD_SECONDS=3  # Lower = faster detection
```

### Performance Tuning

**High CPU Usage**:
- Reduce video resolution at source
- Increase processing interval in main loop
- Use hardware acceleration if available

**Memory Usage**:
- Reduce BUFFER_SECONDS (default: 10)
- Process every Nth frame instead of all frames

**Detection Accuracy**:
- Ensure good lighting
- Position camera at face level
- Adjust confidence thresholds
- Test with known scenarios

## Monitoring

### Logs
System prints detailed logs to console:
- Detection events
- Buffer status
- Network connectivity
- Error conditions

### Database
Check Supabase dashboard for:
- Event history
- Detection patterns
- System uptime
- Error frequencies

## Next Steps

### Adding More Cameras
1. Create multiple VideoStream instances
2. Run separate detection loops
3. Include camera ID in event data
4. Update database schema

### Custom Behaviors
1. Add new detector classes
2. Implement detection logic
3. Register with BehaviorDetector
4. Update event types in config

### Fighting Detection
- Use pose estimation (MediaPipe Pose)
- Detect rapid movements
- Analyze body language
- Add motion intensity thresholds

## Support

- Check logs for error messages
- Verify all dependencies are installed
- Test individual components with test_system.py
- Review configuration in .env file