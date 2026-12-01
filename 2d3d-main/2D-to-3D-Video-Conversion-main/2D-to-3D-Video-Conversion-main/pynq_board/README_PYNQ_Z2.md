# PYNQ-Z2 synchronized 2D-to-3D player

## Files

- `pynq_board/board_player.py` — replacement PYNQ-Z2 player.

Copy the replacement file into your existing project at `pynq_board/board_player.py`.
Do not replace the Windows `player/player_with_audio.py` or shared `core/` and `neuro/` modules.

## Board requirements

- PYNQ-Z2 with a PYNQ image that still supports this board (PYNQ 3.1 / 3.0 / 2.7 images are listed for PYNQ-Z2; PYNQ 4.0 removed PYNQ-Z1/Z2 support).
- The standard PYNQ-Z2 Base Overlay (`base.bit`) with HDMI output and ADAU1761 audio.
- OpenCV, NumPy, the project's existing `core/` and `neuro/` modules.
- FFmpeg and FFprobe: `sudo apt update && sudo apt install ffmpeg`
- Run from the project root so `core/`, `neuro/`, `settings.json`, and `pynq_board/` resolve correctly.

## Run

```bash
python3 pynq_board/board_player.py
```

Or choose a file and option directly:

```bash
python3 pynq_board/board_player.py videos/sample.mp4 --option 1
```

Options: `1` real-time 3D, `2` neuromorphic 3D, `3` depth-map preview.

If processing is too slow, reduce the processing width:

```bash
python3 pynq_board/board_player.py videos/sample.mp4 --option 1 --max-width 240
```

## Controls

Use a real Linux terminal/SSH terminal (not a notebook cell input prompt):

- `P`: pause / resume
- `R`: restart from the beginning
- `Q`: quit

Audio is sent to the PYNQ-Z2 headphone output. Video is sent to HDMI.

## Synchronization design

1. FFmpeg extracts the first audio stream to stereo, 48 kHz, 24-bit PCM WAV.
2. The WAV is read in small chunks and converted to the 32-bit padded sample words expected by the PYNQ ADAU1761 driver. This avoids loading the entire audio track into one large board buffer.
3. Audio playback runs in a worker thread. Its timeline is derived from the number of samples played and the current chunk's playback time.
4. Video frames are processed in a separate worker thread and placed in a bounded queue with `frame_index / FPS` timestamps.
5. The HDMI loop displays frames against the audio timeline. If processing runs out of ready frames, audio pauses at the next audio-chunk boundary; playback resumes when video frames are ready.
6. Silent videos use a pauseable monotonic software clock.

The PYNQ `AudioADAU1761.play()` call is blocking and the documented API does not provide a media-position, pause, or seek method. Therefore this implementation uses short 100 ms audio chunks. Pause/restart takes effect at a chunk boundary (normally within about 100 ms), rather than being sample-exact. The audio clock is sample-derived with a software estimate during the active chunk; it is not a hardware read-pointer clock.

Video timestamps use `frame_index / FPS`, suitable for constant-frame-rate videos. Variable-frame-rate files may have residual timing error because OpenCV does not provide reliable per-frame presentation timestamps across all backends.

## Validation status

The Python file was syntax-checked, and the PCM conversion/audio-worker logic passed a simulated smoke test on a desktop environment. This is not a hardware test. HDMI output, ADAU1761 playback, actual board timing, installed PYNQ version, and performance must still be verified on the target PYNQ-Z2.
