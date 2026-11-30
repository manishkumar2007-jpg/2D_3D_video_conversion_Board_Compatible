"""Audio playback and master-clock wrapper using Qt Multimedia.

The video renderer reads this player's position as its timing reference.
This keeps audio and video in one media timeline without changing the
existing player modules.
"""
import os
import time

from PySide6.QtCore import QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer


class AudioPlayer:
    def __init__(self, media_path, app, volume=1.0):
        self.app = app
        self.player = QMediaPlayer()
        self.output = QAudioOutput()
        self.output.setVolume(max(0.0, min(1.0, float(volume))))
        self.player.setAudioOutput(self.output)

        # Ask Qt for frequent position updates so the video loop can follow
        # the audio timeline closely.
        #self.player.setNotifyInterval(10)
        self.player.setSource(QUrl.fromLocalFile(os.path.abspath(media_path)))

    def wait_until_ready(self, timeout_seconds=20):
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            status = self.player.mediaStatus()

            if status in (
                QMediaPlayer.MediaStatus.LoadedMedia,
                QMediaPlayer.MediaStatus.BufferedMedia,
            ):
                if not self.player.hasAudio():
                    raise RuntimeError(
                        "The selected video does not contain an audio stream."
                    )
                return

            if status == QMediaPlayer.MediaStatus.InvalidMedia:
                detail = self.player.errorString() or "Unsupported media file."
                raise RuntimeError(f"Qt could not load the video's audio: {detail}")

            if self.player.error() != QMediaPlayer.Error.NoError:
                detail = self.player.errorString() or "Unknown media error."
                raise RuntimeError(f"Audio loading failed: {detail}")

            time.sleep(0.01)

        detail = self.player.errorString() or "Media loading timed out."
        raise RuntimeError(f"Could not prepare audio: {detail}")

    def play(self):
        self.player.play()
        self.app.processEvents()

    def pause(self):
        self.player.pause()
        self.app.processEvents()

    def position_seconds(self):
        return max(0.0, self.player.position() / 1000.0)

    def duration_seconds(self):
        return max(0.0, self.player.duration() / 1000.0)

    def seek_seconds(self, seconds):
        self.player.setPosition(max(0, int(seconds * 1000)))
        self.app.processEvents()

    def is_finished(self):
        return (
            self.player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia
            or self.player.playbackState() == QMediaPlayer.PlaybackState.StoppedState
        )

    def stop(self):
        self.player.stop()
        self.app.processEvents()
