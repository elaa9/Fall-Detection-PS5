"""
Live camera capture for real-time fall detection.

A background thread continuously reads frames from the camera and keeps only
the most recent one. The processing loop (YOLO + pose + state machine) is often
slower than the camera frame rate; reading directly with cv2.VideoCapture would
then consume stale buffered frames and the displayed video would drift further
and further behind reality. Always processing the latest frame keeps the
detection truly real-time.
"""

import os
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np

CameraSource = Union[int, str]


def open_capture(source: CameraSource) -> cv2.VideoCapture:
    """Opens a webcam index or a stream URL, using DirectShow on Windows for webcams."""
    if isinstance(source, int) and os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(source)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


class LiveCameraStream:
    """Thread-backed camera reader that always exposes the newest frame."""

    def __init__(self, source: CameraSource, width: Optional[int] = None, height: Optional[int] = None,
                 reconnect: bool = True):
        self.source = source
        self.width = width
        self.height = height
        self.reconnect = reconnect

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------ setup
    def _open(self) -> bool:
        cap = open_capture(self.source)
        if not cap.isOpened():
            cap.release()
            self.last_error = f"Impossible d'ouvrir la source caméra : {self.source!r}"
            return False
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap
        self.last_error = None
        return True

    def start(self, first_frame_timeout_s: float = 8.0) -> bool:
        """Opens the camera and starts the reader thread. Returns False if no frame arrives."""
        if not self._open():
            return False
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, name="LiveCameraStream", daemon=True)
        self._thread.start()

        deadline = time.monotonic() + first_frame_timeout_s
        while time.monotonic() < deadline:
            if self._frame is not None:
                return True
            time.sleep(0.05)
        self.last_error = "La caméra est ouverte mais n'envoie aucune image."
        self.stop()
        return False

    # ----------------------------------------------------------------- reader
    def _reader_loop(self):
        failures = 0
        while self._running:
            cap = self._cap
            ok, frame = (cap.read() if cap is not None else (False, None))
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self._frame = frame
                    self._frame_seq += 1
                continue

            failures += 1
            if failures < 25:
                time.sleep(0.02)
                continue
            # Persistent failure: try to reconnect (useful for IP / RTSP cameras)
            if not self.reconnect:
                self.last_error = "Flux caméra interrompu."
                self._running = False
                break
            if cap is not None:
                cap.release()
            self._cap = None
            time.sleep(1.0)
            if self._running:
                self._open()
            failures = 0

    # ----------------------------------------------------------------- access
    def read(self, last_seq: int = -1, timeout_s: float = 2.0) -> Tuple[Optional[np.ndarray], int]:
        """
        Returns (frame_copy, seq) for the newest frame whose seq differs from last_seq.
        Waits up to timeout_s for a new frame; returns (None, last_seq) on timeout.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                if self._frame is not None and self._frame_seq != last_seq:
                    return self._frame.copy(), self._frame_seq
            if not self._running or time.monotonic() >= deadline:
                return None, last_seq
            time.sleep(0.005)

    @property
    def is_running(self) -> bool:
        return self._running

    def stop(self):
        self._running = False
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
