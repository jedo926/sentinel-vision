#!/usr/bin/env python3
"""
Simple macOS webcam test utility for the CCTV system.

Features:
- List available camera devices
- Select camera index
- Optional width/height
- Live preview window with key controls
- Optional snapshot saving
- Auto-exit after duration
"""
import argparse
import sys
import time
from typing import List, Optional, Tuple

import cv2


def _get_default_backend() -> int:
    """Prefer AVFoundation on macOS for more reliable webcam access."""
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def list_cameras(max_index: int = 10, backend: Optional[int] = None) -> List[int]:
    """Probe camera indices and return the ones that open successfully."""
    available = []
    be = backend if backend is not None else _get_default_backend()
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, be)
        if cap is not None and cap.isOpened():
            available.append(idx)
            cap.release()
    return available


def _open_camera(index: int, width: Optional[int], height: Optional[int], backend: Optional[int]) -> Tuple[Optional[cv2.VideoCapture], Optional[Tuple[int, int]], float]:
    """Open camera with optional resolution and return (cap, (w,h), fps)."""
    be = backend if backend is not None else _get_default_backend()
    cap = cv2.VideoCapture(index, be)
    if not cap or not cap.isOpened():
        return None, None, 0.0

    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    # Read one frame to confirm
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None, None, 0.0

    h, w = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    return cap, (w, h), float(fps)


def test_camera(index: int = 0,
                width: Optional[int] = None,
                height: Optional[int] = None,
                preview: bool = True,
                duration: float = 0.0,
                snapshot: Optional[str] = None,
                backend: Optional[str] = None) -> bool:
    """Test webcam access.

    Returns True on success, False on failure.
    """
    backend_map = {
        None: None,
        "auto": None,
        "any": cv2.CAP_ANY,
        "avfoundation": cv2.CAP_AVFOUNDATION,
    }
    backend_flag = backend_map.get(backend, None)

    print("Testing camera access...")
    cap, res, fps = _open_camera(index, width, height, backend_flag)
    if not cap:
        print(
            "❌ Cannot access camera. Please check:\n"
            "  1. System Settings → Privacy & Security → Camera\n"
            "  2. Enable camera access for Terminal/Python\n"
            "  3. Restart terminal after granting permission\n"
            "  4. If using macOS, try backend: --backend avfoundation"
        )
        return False

    w, h = res if res else (0, 0)
    print(f"✅ Camera opened successfully! Index={index} Resolution={w}x{h} FPS={fps:.1f}")

    # Read a few frames without preview to verify stability
    for i in range(5):
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"  Frame {i+1}: Failed to read ❌")
            cap.release()
            return False
        fh, fw = frame.shape[:2]
        print(f"  Frame {i+1}: {fw}x{fh} pixels ✓")
        time.sleep(0.1)

    if not preview:
        cap.release()
        print("🎉 Camera test successful! Ready for CCTV system.")
        return True

    print("📺 Opening preview window. Controls: 'q' to quit, 's' to save snapshot")
    start_time = time.time()
    window_name = f"Camera {index}"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    last_fps_time = time.time()
    frames_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Warning: failed to read frame")
                continue

            frames_count += 1
            now = time.time()
            elapsed = now - last_fps_time
            inst_fps = 0.0
            if elapsed >= 1.0:
                inst_fps = frames_count / elapsed
                frames_count = 0
                last_fps_time = now

            # Overlay text
            overlay = frame.copy()
            text = f"{w}x{h} | FPS:{inst_fps:.1f} (dev) | q:quit s:snapshot"
            cv2.putText(overlay, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(window_name, overlay)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s') and snapshot:
                cv2.imwrite(snapshot, frame)
                print(f"💾 Snapshot saved to {snapshot}")

            if duration and (time.time() - start_time) >= duration:
                print("⏱️ Duration reached, closing preview…")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("🎉 Camera test successful! Ready for CCTV system.")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test webcam access and preview on macOS")
    parser.add_argument("--list", action="store_true", help="List available camera indices and exit")
    parser.add_argument("--index", type=int, default=0, help="Camera index to open (default: 0)")
    parser.add_argument("--width", type=int, help="Requested capture width")
    parser.add_argument("--height", type=int, help="Requested capture height")
    parser.add_argument("--no-preview", action="store_true", help="Do not open preview window")
    parser.add_argument("--duration", type=float, default=0.0, help="Auto-close preview after N seconds (0 = infinite)")
    parser.add_argument("--snapshot", type=str, help="File path to save snapshot when pressing 's'")
    parser.add_argument("--backend", choices=["auto", "any", "avfoundation"], default="auto",
                        help="Video backend (macOS: try 'avfoundation' if issues)")
    parser.add_argument("--probe-max", type=int, default=10, help="Max index to probe when listing devices")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list:
        be = {"auto": None, "any": cv2.CAP_ANY, "avfoundation": cv2.CAP_AVFOUNDATION}.get(args.backend)
        devices = list_cameras(max_index=args.probe_max, backend=be)
        if devices:
            print("Available cameras:")
            for d in devices:
                print(f"  - Index {d}")
        else:
            print("No cameras detected. If on macOS, ensure permissions are granted.")
        sys.exit(0)

    ok = test_camera(
        index=args.index,
        width=args.width,
        height=args.height,
        preview=not args.no_preview,
        duration=args.duration,
        snapshot=args.snapshot,
        backend=args.backend,
    )
    sys.exit(0 if ok else 1)