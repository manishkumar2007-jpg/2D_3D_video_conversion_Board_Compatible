# 2D to 3D Anaglyph Video Conversion & Player

Convert standard 2D videos into high-quality Red/Cyan 3D Anaglyph videos with full audio preservation, and play them smoothly at normal video speed (30+ FPS) without any lag or delay.

---

## Why Was Real-Time Playback Slow?
Deep learning models (like Depth-Anything-V2) take 300ms–1000ms+ per frame on CPU/integrated graphics. Running AI depth estimation inside the live playback loop forces the video to crawl at 1–2 FPS.

### The Solution:
1. **Convert to 3D MP4**: The video is pre-rendered using batched AI depth estimation, disparity calculation, stereo remapping, and red/cyan anaglyph rendering. Original audio is preserved and synchronized automatically.
2. **Smooth Playback**: The converted 3D MP4 video plays at full native 2D framerate (30 FPS, 60 FPS) with zero delay in any media player (VLC, Windows Media Player) or in our built-in 3D player.

---

## Requirements:
- Windows 10/11
- Python 3.10+
- Red/Cyan 3D glasses

---

## Quick Start:
Run any of the one-click launchers from the root folder:
- **`run_start.bat`**: Interactive suite menu.
- **`run_converter.bat`**: Convert any 2D video to 3D MP4.
- **`run_player.bat`**: High-speed, smooth 3D video player.
- **`run_calibration.bat`**: Visual GUI to calibrate 3D strength and depth.

Or via command line:
```bash
# 1. Convert 2D video to 3D MP4
python convert_video.py --input videos/sample.mp4 --output videos/sample_3d.mp4

# 2. Play converted 3D video at full speed without delay
python player/player.py videos/sample_3d.mp4

# 3. Interactive launcher
python 2d3dstart.py
```

---

## Player Controls:
- **SPACE**: Pause / Resume
- **LEFT / A**: Rewind 5 seconds
- **RIGHT / D**: Fast-forward 5 seconds
- **R**: Restart from beginning
- **O**: Open in default system media player (VLC, Windows Media Player)
- **Q / ESC**: Exit player

---

## Architecture:
```
2D Video
   ↓
Batched Depth Estimation (Depth-Anything-V2)
   ↓
Temporal Depth Smoothing
   ↓
Disparity Mapping (Cached Meshgrid)
   ↓
Stereo Remapping (Left / Right Eyes)
   ↓
Red/Cyan Anaglyph Generation
   ↓
Audio Stream Synchronization (FFmpeg)
   ↓
Converted 3D MP4 Video (Smooth 30 FPS Playback)
```
