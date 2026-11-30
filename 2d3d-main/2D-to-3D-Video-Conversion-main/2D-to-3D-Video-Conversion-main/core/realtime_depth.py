import cv2
import numpy as np


class RealTimeDepthEngine:
    """
    High-speed real-time depth generator (<2ms per frame on CPU).
    Combines:
    1. Perspective gradient (ground-plane geometry)
    2. Edge saliency & focus contrast
    3. Motion parallax from frame-to-frame temporal difference
    4. Center-weighted radial focus
    """

    def __init__(self, height=360, width=640):
        self.height = height
        self.width = width
        self.prev_gray = None
        self._init_static_priors(height, width)

    def _init_static_priors(self, height, width):
        # Vertical perspective prior: bottom = near (1.0), top = far (0.0)
        y = np.linspace(0.0, 1.0, height, dtype=np.float32)
        # Power curve for natural horizon curve
        self.perspective = np.tile(np.power(y, 1.3)[:, np.newaxis], (1, width))

        # Radial center prior
        cx = width / 2.0
        cy = height * 0.6  # slightly below center
        y_coords, x_coords = np.ogrid[:height, :width]
        dist_sq = ((x_coords - cx) / width) ** 2 + ((y_coords - cy) / height) ** 2
        radial = 1.0 - np.clip(np.sqrt(dist_sq) * 1.2, 0.0, 1.0)
        self.radial_prior = radial.astype(np.float32)

    def estimate(self, frame):
        """Generate real-time depth map in <2ms."""
        h, w = frame.shape[:2]
        if (h, w) != (self.height, self.width):
            self.height, self.width = h, w
            self._init_static_priors(h, w)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Edge & contrast saliency (depth from focus)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(sobel_x, sobel_y)
        edge_norm = cv2.normalize(edge_mag, None, 0.0, 1.0, cv2.NORM_MINMAX)

        # Smooth edges so depth transitions naturally
        edge_blur = cv2.GaussianBlur(edge_norm, (21, 21), 0)

        # 2. Motion parallax (temporal difference)
        if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self.prev_gray).astype(np.float32)
            diff_norm = cv2.normalize(diff, None, 0.0, 1.0, cv2.NORM_MINMAX)
            motion_blur = cv2.GaussianBlur(diff_norm, (25, 25), 0)
        else:
            motion_blur = np.zeros((h, w), dtype=np.float32)

        self.prev_gray = gray

        # Combine priors
        depth = (
            0.50 * self.perspective +
            0.25 * edge_blur +
            0.15 * self.radial_prior +
            0.10 * motion_blur
        )

        depth = cv2.normalize(depth, None, 0.0, 1.0, cv2.NORM_MINMAX)
        return depth

