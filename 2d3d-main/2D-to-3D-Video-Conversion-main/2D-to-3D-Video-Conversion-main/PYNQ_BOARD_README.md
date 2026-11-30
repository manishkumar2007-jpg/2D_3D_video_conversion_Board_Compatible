# PYNQ-Z2 Option 1: board-side video + audio player

This is a **separate board-side software playback path** added to the project.
The original desktop files and the existing project files are retained.

## What this version does

- Decodes a video file using OpenCV on the PYNQ-Z2 ARM processor.
- Reuses the existing project modules:
  - `core/realtime_depth.py`
  - `core/stereo.py`
  - `core/anaglyph.py`
  - `core/temporal_smoothing.py`
- Outputs the processed anaglyph frames to the board's HDMI OUT using the
  standard PYNQ-Z2 Base Overlay video output.
- Extracts the video's audio to stereo 48 kHz / 24-bit PCM WAV using FFmpeg.
- Plays the WAV through `base.audio` (the PYNQ-Z2 ADAU1761 headphone output).
- Uses a monotonic software timeline to choose video frames and skip late
  frames when CPU processing falls behind.

## Important scope and limitations

1. This first board version uses **CPU-side video processing** on the Zynq ARM
   processor. It does not claim 30 FPS. The default processing width is 320
   pixels to reduce the workload. Actual frame rate depends on the video,
   PYNQ image, OpenCV build and board load.
2. Audio is played using the PYNQ Base Overlay audio API. The player runs that
   blocking playback call in a worker thread and uses a monotonic clock as the
   video timeline. This is practical synchronization, not sample-accurate
   hardware genlock. Measure the result on the actual board.
3. This initial version is a playback test. Pause, seek, restart and keyboard
   controls are not implemented. Use Ctrl+C in the board terminal to request
   exit.
4. Audio is loaded into the PYNQ audio driver's buffer before playback. Very
   long files may use substantial board RAM. Begin with a short test clip.
5. The board must boot a PYNQ-Z2 image that includes the standard `base.bit`
   Base Overlay. Connect a monitor to HDMI OUT and headphones/speakers to the
   board's HP/MIC audio jack.
6. This version does **not** use `fpga_pynq/neuro_3d.bit`. The uploaded project
   does not contain a generated `.bit` or `.hwh` file, and its current custom
   HLS/Vivado design is not yet a complete file-player pipeline. See the audit
   notes below.

## Board prerequisites

On the PYNQ-Z2, check:

```bash
python3 -c "import pynq, cv2, numpy; print('PYNQ, OpenCV and NumPy imports OK')"
which ffmpeg
```

If FFmpeg is missing:

```bash
sudo apt update
sudo apt install -y ffmpeg
```

Do not install desktop-only packages such as PySide6, torch or transformers
for this board playback path. The PYNQ image normally provides the PYNQ
drivers and commonly includes OpenCV; verify the imports above on your image.

## Copy and run

Copy the complete project folder to the board, for example:

`/home/xilinx/jupyter_notebooks/2d3d-main/`

From that project root, run:

```bash
python3 run_pynq_option1.py videos/sample.mp4
```

Or specify a video path:

```bash
python3 run_pynq_option1.py /home/xilinx/videos/test_clip.mp4
```

Optional processing width:

```bash
python3 run_pynq_option1.py videos/sample.mp4 --max-width 240
```

Start with a short MP4 containing a common H.264 video and AAC audio track.
The file must be accessible on the board filesystem.

## Hardware connections

- PYNQ-Z2 HDMI OUT -> monitor/TV
- PYNQ-Z2 HP/MIC headphone output -> headphones or powered speakers
- Power the board with its recommended supply.

HDMI OUT and the audio headphone output are independent physical outputs.
Audio is not carried through HDMI by this application.

## Files added

- `pynq_board/board_player.py` — board playback implementation
- `run_pynq_option1.py` — command-line launcher
- `PYNQ_BOARD_README.md` — this guide

## Audit of the uploaded project

The original project already contains a `fpga_pynq/` folder, but it is not
ready to run as a custom overlay as uploaded:

- No generated `neuro_3d.bit` or `neuro_3d.hwh` is included.
- `neuro_3d_pynq.py` expects `self.ol.video.hdmi_in` and
  `self.ol.video.hdmi_out`, plus `self.ol.neuro_3d_ip`.
- The supplied `build_overlay.tcl` does not instantiate the PYNQ video
  subsystem/VDMA hierarchy that provides the expected `ol.video` object.
- The HLS stream ports are connected directly to the DVI/RGB IP interfaces
  in the Tcl file; the required AXI-stream video integration, timing,
  reset/clock wiring and frame-buffer path are not completed there.
- The existing custom FPGA application is an HDMI-input processing concept,
  not a file decoder/player. It also has no audio path.

Therefore this add-on deliberately uses the official Base Overlay for HDMI
output and audio rather than pretending the unfinished custom overlay works.
The HLS accelerator can be integrated later after its hardware design is
completed and built in Vivado/Vitis HLS.

## What has and has not been verified

The Python files are syntax-checked on the development host. They cannot be
hardware-tested here. Final validation requires the actual PYNQ-Z2, its
installed PYNQ image/Base Overlay, HDMI monitor and headphone/speaker output.
