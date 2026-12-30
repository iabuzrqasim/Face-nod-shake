"""Image measurement only (no learning): median optical flow inside a fixed box."""
import cv2
import numpy as np
import config


def open_camera():
    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)   # DSHOW is reliable on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Cannot open the webcam. Close other apps that use it.")
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    return cv2.flip(frame, 1) if ok else None        # mirror view, like a mirror


def box_pixels(shape):
    h, w = shape[:2]
    fx, fy, fw, fh = config.BOX_FRAC
    return int(fx * w), int(fy * h), int(fw * w), int(fh * h)


def draw_box(frame, color=(0, 255, 0)):
    x, y, w, h = box_pixels(frame.shape)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)


class FlowMeter:
    """update(frame, t) -> (t, dx, dy) for the move since the last frame.
    dx, dy = median point shift / box size / seconds  (box-widths per second)."""

    def __init__(self):
        self.prev, self.t = None, None

    def update(self, frame, t):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out = None
        if self.prev is not None and t > self.t:
            x, y, w, h = box_pixels(gray.shape)
            mask = np.zeros_like(gray)
            mask[y:y + h, x:x + w] = 255                                # look inside the box only
            p0 = cv2.goodFeaturesToTrack(self.prev, config.MAX_CORNERS, 0.01, 7, mask=mask)
            dx = dy = 0.0
            if p0 is not None and len(p0) >= config.MIN_POINTS:
                p1, status, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None)
                good = status.ravel() == 1
                if good.sum() >= config.MIN_POINTS:
                    move = (p1[good] - p0[good]).reshape(-1, 2)
                    dt = t - self.t
                    dx = float(np.median(move[:, 0])) / w / dt
                    dy = float(np.median(move[:, 1])) / h / dt
            out = (t, dx, dy)
        self.prev, self.t = gray, t
        return out


def resample(times, values):
    """times: seconds from clip start (increasing); values: (n, 2) of [dx, dy].
    Returns (N_STEPS, 2) on an even 20 FPS grid by linear interpolation."""
    grid = np.arange(config.N_STEPS) / config.FPS
    return np.stack([np.interp(grid, times, values[:, i]) for i in range(2)], axis=1)
