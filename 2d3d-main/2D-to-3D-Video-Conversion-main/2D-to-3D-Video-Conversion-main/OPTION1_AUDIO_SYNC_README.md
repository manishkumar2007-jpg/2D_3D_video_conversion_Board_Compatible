# Option 1 — Desktop audio/video synchronization test

## What this adds

This package adds a separate desktop launcher for the existing **Option 1:
Online Real-Time 3D Player**. When you select an MP4/video file, the new
launcher plays its original audio while the existing real-time depth,
stereo and anaglyph processing is performed on the video frames.

**No PYNQ-Z2 board is required for this test.** This is a PC/laptop software
test, not HDMI-input audio extraction or FPGA/I2S code.

## Existing files

The original project files are included unchanged. The existing
`2d3dstart.py`, `player/player.py`, `core/`, `neuro/` and `fpga_pynq/`
files are not edited by this add-on.

## Install

From the project root, in the same Python environment used by the project:

```bash
pip install PySide6
```

The project already uses PySide6 for its file picker. The synchronized
player additionally uses `PySide6.QtMultimedia` (`QMediaPlayer` and
`QAudioOutput`) to play the audio track and expose its playback position.

If `QtMultimedia` cannot be imported, update/install PySide6:

```bash
python -m pip install --upgrade PySide6
```

## Run

From the project root:

```bash
python run_option1_with_audio.py
```

Choose a video that contains an audio track.

## Controls

- `SPACE`: pause/resume audio and video together
- `R`: restart both
- `LEFT` or `A`: rewind 5 seconds
- `RIGHT` or `D`: forward 5 seconds
- `Q` or `ESC`: quit

## Synchronization design

Qt Multimedia plays the source video's audio. Its media position is the
master playback timeline. The OpenCV video loop displays the frame
corresponding to that audio position. If video processing falls behind,
older frames are skipped rather than intentionally delaying the audio.

This is a practical desktop synchronization implementation. Actual
synchronization quality depends on the PC, video codec, audio backend,
frame-processing speed and media file. It is not a hard real-time guarantee.

## Troubleshooting

- **No audio:** confirm the selected file contains an audio stream and that
  the PC's audio output is working.
- **Unsupported media / audio load error:** try an MP4 with a common
  H.264 video + AAC audio combination and update PySide6.
- **QtMultimedia import error:** run the install command above in the same
  environment used to launch the project.
- **Video appears behind audio:** the real-time 3D processing may be too
  slow on the PC. The player follows the audio clock and may skip frames.
- **Audio is absent in the source file:** this add-on reports that no audio
  stream was found; it does not synthesize or add audio.

## Scope

This add-on is for testing desktop Option 1 now, without a board. It does
not implement live HDMI audio packet extraction, FPGA RTL, an I2S transmitter,
or a combined PYNQ-Z2 overlay. Those are separate hardware tasks.
