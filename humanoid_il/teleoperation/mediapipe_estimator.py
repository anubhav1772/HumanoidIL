"""CPU MediaPipe Tasks backend; synchronous VIDEO mode for the first benchmark."""
from pathlib import Path

import numpy as np

from .pose import PoseFrame


class MediaPipeEstimator:
    def __init__(self, model_path: Path, confidence=0.5):
        import mediapipe as mp

        if not Path(model_path).is_file():
            raise FileNotFoundError(f'Model not found: {model_path}')
        if not 0 <= confidence <= 1:
            raise ValueError('confidence must be in [0, 1]')
        self._mp = mp
        self._last_ms = -1
        self._origin_ns = None
        self._last_ns = -1
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=confidence, min_pose_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def estimate(self, rgb, timestamp_ns):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('Expected H x W x 3 uint8 RGB image')
        if timestamp_ns <= self._last_ns:
            raise ValueError('Capture timestamps must strictly increase')
        if self._origin_ns is None:
            self._origin_ns = timestamp_ns
        ms = max(self._last_ms + 1, (timestamp_ns - self._origin_ns) // 1_000_000)
        self._last_ms, self._last_ns = ms, timestamp_ns
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, ms)
        if not result.pose_landmarks or not result.pose_world_landmarks:
            return None
        image_lm, world_lm = result.pose_landmarks[0], result.pose_world_landmarks[0]
        xyz = lambda landmarks: np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)
        visibility = np.array([p.visibility if p.visibility is not None else 0.0 for p in image_lm])
        presence = np.array([p.presence if p.presence is not None else 0.0 for p in image_lm])
        return PoseFrame(timestamp_ns, xyz(image_lm), xyz(world_lm), visibility, presence)

    def close(self):
        self._landmarker.close()
