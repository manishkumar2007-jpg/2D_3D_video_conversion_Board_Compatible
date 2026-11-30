import numpy as np


class TimeSurface:
    """
    Neuromorphic Spatio-Temporal Exponential Time Surface (TOS / SITS).
    Maps discrete asynchronous event streams into continuous decaying surfaces:
        S(x, y, t) = exp( - (t - T_last(x, y)) / tau )
    Where:
        - T_last(x, y) is the timestamp of the latest spike at (x, y)
        - tau is the biological decay time constant (default: 50 ms)
    Enables computation of motion parallax, velocity gradients, and depth.
    """

    def __init__(self, tau=0.08):
        self.tau = float(tau)  # 80ms decay constant
        self.last_timestamps = None
        self.current_time = 0.0

    def reset(self):
        self.last_timestamps = None
        self.current_time = 0.0

    def update(self, event_mask, timestamp_sec):
        """
        Update the time surface with newly arrived spikes.

        Args:
            event_mask (np.ndarray): 2D boolean array (True where an ON/OFF event occurred).
            timestamp_sec (float): Current physical time in seconds.

        Returns:
            np.ndarray: 2D float32 array in [0.0, 1.0] representing the active time surface.
        """
        self.current_time = timestamp_sec
        h, w = event_mask.shape[:2]

        if self.last_timestamps is None or self.last_timestamps.shape != (h, w):
            # Initialize with time far in the past (-inf)
            self.last_timestamps = np.full((h, w), -1000.0, dtype=np.float32)

        # Update timestamps for pixels that spiked at this moment
        self.last_timestamps[event_mask] = timestamp_sec

        # Compute exponential temporal decay: S = exp(-(t - T) / tau)
        delta_t = self.current_time - self.last_timestamps
        delta_t = np.maximum(0.0, delta_t)

        surface = np.exp(-delta_t / self.tau).astype(np.float32)
        return surface

