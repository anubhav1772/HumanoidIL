"""Pose-only recording, preserving missing detections and time alignment."""
import numpy as np

from .pose import LANDMARK_NAMES


class PoseRecorder:
    def __init__(self):
        self.rows = []

    def append(self, timestamp_ns, pose, inference_ms):
        if self.rows and timestamp_ns <= self.rows[-1][0]:
            raise ValueError('Recording timestamps must strictly increase')
        if pose is not None and pose.timestamp_ns != timestamp_ns:
            raise ValueError('Pose timestamp differs from capture timestamp')
        if not np.isfinite(inference_ms) or inference_ms < 0:
            raise ValueError('Invalid inference duration')
        self.rows.append((timestamp_ns, pose, inference_ms))

    def save(self, path):
        if not self.rows:
            raise ValueError('No frames to record')
        n = len(self.rows)
        image = np.full((n, 33, 3), np.nan, dtype=np.float32)
        world = image.copy()
        visibility = np.zeros((n, 33), dtype=np.float32)
        presence = visibility.copy()
        detected = np.zeros(n, dtype=bool)
        for i, (_, pose, _) in enumerate(self.rows):
            if pose is not None:
                image[i], world[i] = pose.image_xyz, pose.world_xyz
                visibility[i], presence[i], detected[i] = pose.visibility, pose.presence, True
        ts = np.array([r[0] for r in self.rows], dtype=np.int64)
        with open(path, 'xb') as f:
            np.savez_compressed(f, schema_version=1, backend='mediapipe', landmark_names=LANDMARK_NAMES,
                                timestamp_ns=ts, time_s=(ts-ts[0])*1e-9, detected=detected, image_xyz=image,
                                world_xyz=world, visibility=visibility, presence=presence,
                                inference_ms=np.array([r[2] for r in self.rows]))
