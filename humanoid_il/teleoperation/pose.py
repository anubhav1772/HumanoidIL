"""Common pose contract for monocular human motion acquisition."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

LANDMARK_NAMES = (
    'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner', 'right_eye', 'right_eye_outer',
    'left_ear', 'right_ear', 'mouth_left', 'mouth_right', 'left_shoulder', 'right_shoulder', 'left_elbow',
    'right_elbow', 'left_wrist', 'right_wrist', 'left_pinky', 'right_pinky', 'left_index', 'right_index',
    'left_thumb', 'right_thumb', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle',
    'right_ankle', 'left_heel', 'right_heel', 'left_foot_index', 'right_foot_index',
)
CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
               (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32))


@dataclass(frozen=True)
class PoseFrame:
    timestamp_ns: int  # Host monotonic time at frame retrieval; not sensor exposure time.
    image_xyz: np.ndarray  # (33, 3), normalized image x/y; relative z.
    world_xyz: np.ndarray  # (33, 3), estimated metres, hip-relative; not global root pose.
    visibility: np.ndarray  # (33,), estimator scores, not calibrated uncertainty.
    presence: np.ndarray

    def __post_init__(self):
        for name, shape in [('image_xyz', (33, 3)), ('world_xyz', (33, 3)), ('visibility', (33,)), ('presence', (33,))]:
            arr = np.asarray(getattr(self, name), dtype=np.float32).copy()
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f'Invalid {name}: expected finite {shape}')
            if name in ('visibility', 'presence') and np.any((arr < 0) | (arr > 1)):
                raise ValueError(f'{name} must be in [0, 1]')
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        if self.timestamp_ns < 0:
            raise ValueError('timestamp_ns must be nonnegative')

    def valid_joints(self, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError('threshold must be in [0, 1]')
        return (self.visibility >= threshold) & (self.presence >= threshold)


class PoseEstimator(Protocol):
    def estimate(self, rgb: np.ndarray, timestamp_ns: int) -> PoseFrame | None: ...
    def close(self) -> None: ...
