# 2D to 3D Anaglyph Video Conversion & Player

Convert standard 2D videos into red/cyan anaglyph 3D video using depth estimation, temporal smoothing, disparity mapping, stereo remapping, and anaglyph generation.

The project has two separate playback implementations:

- **Windows player** – the desktop application and its existing GUI-based workflow.
- **PYNQ-Z2 board player** – a board-specific implementation intended to run in the PYNQ Linux environment, using the board's video and audio interfaces.

> **Hardware status:** The PYNQ-Z2 player code and setup instructions have been prepared, but playback on the physical board still needs to be tested. HDMI output, audio output, synchronization, processing speed, and controls must be verified on the board before claiming full hardware compatibility.

---

## Project Features

- 2D-to-3D red/cyan anaglyph conversion.
- Depth-based stereo generation.
- Temporal depth smoothing to reduce frame-to-frame flicker.
- Multiple processing modes in the PYNQ-Z2 player.
- Audio playback support in the board-specific player for videos containing audio.
- Silent-video playback support.
- Playback controls in the PYNQ-Z2 player: pause/resume, restart, and exit.

The achievable frame rate and playback smoothness depend on the input video, selected processing mode, model, and available hardware. Real-time performance is not guaranteed on the PYNQ-Z2.

---

## Project Requirements

### Windows

- Windows 10/11
- Python version compatible with the project's Windows dependencies
- Project dependencies installed in the Windows Python environment
- Red/cyan 3D glasses to view the anaglyph effect

Use the Windows player and Windows launchers on Windows. The Windows implementation uses desktop-oriented libraries and should be run separately from the PYNQ-Z2 board player.

### PYNQ-Z2

- PYNQ-Z2 board with a compatible PYNQ Linux image
- Board-side Python environment and the dependencies required by `pynq_board/board_player.py`
- HDMI display connected to the board
- Audio output connected to the board's supported audio output
- A supported video file stored on the board

The PYNQ-Z2 implementation is board-specific. Run it from the board's Linux environment (for example, through its Jupyter terminal or an SSH session), not directly from Windows.

---

## Windows Quick Start

Run the Windows launchers from the project root:

- **`run_start.bat`**: Interactive suite menu.
- **`run_converter.bat`**: Convert a 2D video to a 3D MP4.
- **`run_player.bat`**: Launch the Windows player.
- **`run_calibration.bat`**: Open the calibration interface.

Or use the command line:

```bash
# Convert a 2D video to a 3D MP4
python convert_video.py --input videos/sample.mp4 --output videos/sample_3d.mp4

# Play a converted 3D video using the Windows player
python player/player.py videos/sample_3d.mp4

# Launch the interactive suite
python 2d3dstart.py
```

These commands are for the Windows workflow. They are not the commands for running the PYNQ-Z2 board player.

---

## PYNQ-Z2 Board Setup and Run

1. Copy or clone the project onto the PYNQ-Z2 board.
2. Open a terminal in the board's PYNQ Linux environment.
3. Check that the board image and Python environment support the required PYNQ, video, audio, and image-processing libraries.
4. Confirm that the input video is present on the board. For example, place it in the project's `videos/` directory.
5. From the project root, run the board player.

Example:

```bash
python3 pynq_board/board_player.py videos/sample.mp4 --option 1
```

The board player accepts a video path and an optional processing-mode selection. Check the command-line help in the board script if you need to confirm the available arguments:

```bash
python3 pynq_board/board_player.py --help
```

### Board Processing Modes

The board implementation provides three processing options:

1. **Real-time depth mode** – estimates depth, applies temporal smoothing, calculates disparity, generates the stereo views, and produces the red/cyan anaglyph output.
2. **Neuromorphic depth mode** – uses the neuromorphic depth-processing path before stereo and anaglyph generation.
3. **Depth preview mode** – displays a depth-map preview alongside the source video.

The processing speed can vary significantly between modes. Use a short test video first.

### PYNQ-Z2 Player Controls

The board player uses keyboard controls:

| Key | Action |
|---|---|
| `P` | Pause / resume playback |
| `R` | Restart the video |
| `Q` | Exit the player |

Control availability and behavior should be confirmed during testing on the physical board.

### Audio and Video Output

- Video is intended to be displayed through the board's HDMI output.
- Audio playback is handled by the board-specific audio implementation, rather than the Windows Qt Multimedia player.
- Videos without an audio stream should still be usable in silent playback mode.
- Audio/video synchronization is implemented in the board player, but its accuracy and stability must be measured on the physical PYNQ-Z2.

---

## Windows Player Controls

The Windows player has its own controls. These are separate from the PYNQ-Z2 board controls:

- **SPACE**: Pause / Resume
- **LEFT / A**: Rewind 5 seconds
- **RIGHT / D**: Fast-forward 5 seconds
- **R**: Restart from beginning
- **O**: Open in the default system media player
- **Q / ESC**: Exit player

---

## Architecture

### Video Processing Pipeline

```text
2D Video
   |
   v
Depth Estimation
   |
   v
Temporal Depth Smoothing
   |
   v
Disparity Mapping
   |
   v
Stereo Remapping (Left / Right Views)
   |
   v
Red/Cyan Anaglyph Generation
   |
   v
3D Video Output
```

### PYNQ-Z2 Audio/Video Playback

```text
Input Video
   |
   +--------------------------+
   |                          |
   v                          v
Video Frame Decode        Audio Extraction / Decode
   |                          |
   v                          v
Depth and 3D Processing   Board Audio Playback
   |                          |
   v                          |
HDMI Video Output         Audio Output
   |                          |
   +------------+-------------+
                |
                v
       Audio/Video Timing
       (to be validated on hardware)
```

The board player is a separate hardware-targeted implementation. It does not use the Windows GUI playback stack (PySide6 / Qt Multimedia).

---

## Testing Checklist

Before considering the PYNQ-Z2 version fully validated, test the following on the physical board:

- [ ] Board player starts successfully in the PYNQ Linux environment.
- [ ] Video frames appear on the HDMI display.
- [ ] A video containing audio plays through the board's audio output.
- [ ] A video without audio plays without an audio-related failure.
- [ ] Audio and video remain acceptably synchronized during playback.
- [ ] `P` pauses and resumes playback.
- [ ] `R` restarts playback from the beginning.
- [ ] `Q` exits the player cleanly.
- [ ] All three processing modes run as expected.
- [ ] Playback performance is recorded for the test video and selected mode.

If any test fails, capture the complete terminal output and note the board image version, Python version, input video codec, and processing mode. The board code may need compatibility or performance adjustments based on these results.

---

## Notes

- Do not run `pynq_board/board_player.py` directly with the standard Windows Python environment. The board implementation uses Linux/PYNQ-specific modules and interfaces. A Windows error such as `ModuleNotFoundError: No module named 'termios'` is expected when a Linux-specific module is imported on Windows; it does not by itself indicate a defect in the board code.
- Keep the Windows player and PYNQ-Z2 board player as separate implementations.
- Test with a short, known-compatible video before trying longer or higher-resolution files.
- Actual frame rate, audio/video synchronization, and supported codecs depend on the board image, installed libraries, input media, and processing load.
