"""Webcam capture and MediaPipe HandLandmarker wrapper."""

from dataclasses import dataclass
from pathlib import Path
import ssl
from typing import List, Optional, Tuple
import urllib.request

import certifi
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = tuple(
    (int(conn.start), int(conn.end))
    for conn in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
)


@dataclass
class TrackedFrame:
    """Processed camera frame and normalized 21-point hand landmarks."""

    rgb_frame: Optional[np.ndarray]
    hands: List[List[Tuple[float, float, float]]]
    camera_active: bool
    status_message: str = ""


def ensure_model_file(model_path: Path) -> Path:
    """Download MediaPipe's hand_landmarker.task model if not already present."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=30) as resp:
        model_path.write_bytes(resp.read())
    return model_path


class HandTracker:
    """Manages webcam capture and MediaPipe HandLandmarker inference."""

    def __init__(
        self,
        model_path: Path,
        camera_index: int = 0,
        enable_camera: bool = True,
    ) -> None:
        self.model_path = model_path
        self.camera_index = camera_index
        self.camera_enabled = enable_camera
        self.cap: Optional[cv2.VideoCapture] = None
        self.landmarker: Optional[mp_vision.HandLandmarker] = None
        self.last_error: str = ""

        if enable_camera:
            self._init_landmarker()
            self.open_camera(camera_index)

    def _init_landmarker(self) -> None:
        if self.landmarker is not None:
            return
        try:
            path = ensure_model_file(self.model_path)
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.48,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        except Exception as exc:  # pragma: no cover - hardware/network dependent
            self.last_error = f"Hand model init failed: {exc}"
            self.landmarker = None

    def open_camera(self, camera_index: Optional[int] = None) -> bool:
        if camera_index is not None:
            self.camera_index = camera_index
        self.release_camera()
        self._init_landmarker()

        # Prefer DirectShow on Windows for fast capture startup, with default backend fallback.
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            cap.release()
            self.cap = None
            self.last_error = "No webcam detected — use the Sign Pad or keys 1-9, 0, -, =."
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap = cap
        self.camera_enabled = True
        self.last_error = ""
        return True

    def release_camera(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def toggle_camera(self) -> bool:
        if self.cap is not None and self.cap.isOpened():
            self.camera_enabled = False
            self.release_camera()
            return False
        self.camera_enabled = True
        return self.open_camera(self.camera_index)

    def read_and_detect(self) -> TrackedFrame:
        if not self.camera_enabled or self.cap is None or not self.cap.isOpened():
            return TrackedFrame(
                rgb_frame=None,
                hands=[],
                camera_active=False,
                status_message=self.last_error or "Camera paused — use Sign Pad or press V to enable camera.",
            )

        ok, bgr = self.cap.read()
        if not ok or bgr is None:
            return TrackedFrame(
                rgb_frame=None,
                hands=[],
                camera_active=False,
                status_message="Waiting for camera frame...",
            )

        # Mirror horizontally so hand movements match natural screen expectations.
        bgr = cv2.flip(bgr, 1)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hands: List[List[Tuple[float, float, float]]] = []

        if self.landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect(mp_image)
            for hand_lms in result.hand_landmarks:
                hands.append([(float(lm.x), float(lm.y), float(lm.z)) for lm in hand_lms])

        return TrackedFrame(
            rgb_frame=rgb,
            hands=hands,
            camera_active=True,
            status_message="",
        )

    def close(self) -> None:
        self.release_camera()
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
