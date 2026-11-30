import cv2
import numpy as np


class RetinaDVS:
    """
    Bio-inspired Neuromorphic Dynamic Vision Sensor (DVS) Simulator.
    Models biological retinal ganglion cells:
    - Logarithmic photoreceptor intensity transduction: L = ln(I + eps)
    - Asynchronous event generation on temporal contrast threshold crossings:
        Delta L > +threshold  --> ON event  (polarity = +1, green)
        Delta L < -threshold  --> OFF event (polarity = -1, red)
    - Event sparsity tracking (energy/compute efficiency metric).
    """

    def __init__(self, threshold=0.15, eps=1e-3):
        self.threshold = float(threshold)
        self.eps = float(eps)
        self.last_log_intensity = None
        self.frame_index = 0

    def reset(self):
        """Reset retinal state."""
        self.last_log_intensity = None
        self.frame_index = 0

    def process_frame(self, frame, timestamp_sec=None):
        """
        Process a BGR or grayscale frame and generate neuromorphic events.

        Args:
            frame (np.ndarray): BGR or Grayscale frame.
            timestamp_sec (float, optional): Physical timestamp in seconds.

        Returns:
            dict containing:
                - 'on_mask': boolean mask of ON events (intensity increase)
                - 'off_mask': boolean mask of OFF events (intensity decrease)
                - 'event_count': total number of spikes fired
                - 'sparsity': percentage of silent pixels (computation savings)
                - 'event_frame': BGR visualization (Green = ON, Red = OFF, Black = Silent)
                - 'diff': raw logarithmic intensity difference
        """
        if timestamp_sec is None:
            timestamp_sec = self.frame_index * (1.0 / 30.0)
        self.frame_index += 1

        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        h, w = gray.shape[:2]
        total_pixels = h * w

        # Logarithmic intensity: models human photoreceptor compression
        # L = ln(I / 255.0 + eps)
        norm_gray = gray.astype(np.float32) / 255.0
        log_intensity = np.log(norm_gray + self.eps)

        if self.last_log_intensity is None or self.last_log_intensity.shape != log_intensity.shape:
            self.last_log_intensity = log_intensity.copy()
            zeros_mask = np.zeros((h, w), dtype=bool)
            event_frame = np.zeros((h, w, 3), dtype=np.uint8)
            return {
                "on_mask": zeros_mask,
                "off_mask": zeros_mask,
                "event_count": 0,
                "sparsity": 100.0,
                "event_frame": event_frame,
                "diff": np.zeros((h, w), dtype=np.float32)
            }

        # Temporal logarithmic contrast difference
        diff = log_intensity - self.last_log_intensity

        on_mask = diff > self.threshold
        off_mask = diff < -self.threshold

        # Update reference intensity only for pixels that spiked (asynchronous refractory reset)
        spiked_mask = on_mask | off_mask
        self.last_log_intensity[spiked_mask] = log_intensity[spiked_mask]

        event_count = int(np.count_nonzero(spiked_mask))
        sparsity = (1.0 - (event_count / max(1, total_pixels))) * 100.0

        # Visual DVS representation:
        # Background: Dark slate (15, 15, 15)
        # ON spikes (+ polarity): Bright Green (0, 255, 0)
        # OFF spikes (- polarity): Bright Red (0, 0, 255)
        event_frame = np.full((h, w, 3), 15, dtype=np.uint8)
        event_frame[on_mask] = (0, 255, 60)
        event_frame[off_mask] = (40, 40, 255)

        return {
            "on_mask": on_mask,
            "off_mask": off_mask,
            "event_count": event_count,
            "sparsity": sparsity,
            "event_frame": event_frame,
            "diff": diff
        }

