"""Per-environment reference cursors and world translations (no simulator dependency)."""
import torch


class MultiMotionState:
    def __init__(self, library, origins):
        if origins.ndim != 2 or origins.shape[1] != 3 or origins.device != library.device:
            raise ValueError('Expected [N,3] origins on library device')
        self.library = library
        self.origins = origins
        n = len(origins)
        self.motion_ids = torch.zeros(n, dtype=torch.long, device=library.device)
        self.frame_ids = torch.zeros_like(self.motion_ids)
        self.start_frames = torch.zeros_like(self.motion_ids)
        self.offset = torch.zeros_like(origins)

    def reset(self, ids, motion_ids=None, start_frames=None, generator=None):
        """Assign only selected environments. Explicit motion/start pair or uniform sample."""
        lib = self.library
        lib._indices(ids, 'env_ids')
        if ((ids < 0) | (ids >= len(self.motion_ids))).any() or ids.unique().numel() != ids.numel():
            raise ValueError('Invalid or duplicate environment IDs')
        if motion_ids is None and start_frames is None:
            motion_ids, start_frames = lib.sample_windows(len(ids), generator)
        elif motion_ids is None or start_frames is None:
            raise ValueError('Supply both motion_ids and start_frames, or neither')
        if motion_ids.shape != ids.shape or start_frames.shape != ids.shape:
            raise ValueError('Reset assignment shape mismatch')
        raw = lib.lookup(motion_ids, start_frames)
        if (start_frames + lib.episode_steps >= lib.ends[motion_ids]).any():
            raise ValueError('Start does not leave a full episode horizon')
        offset = self.origins[ids].clone()
        offset[:, :2] -= raw['pos'][:, :2]
        self.motion_ids[ids] = motion_ids
        self.frame_ids[ids] = start_frames
        self.start_frames[ids] = start_frames
        self.offset[ids] = offset
        return self._translate(raw, offset)

    @staticmethod
    def _translate(raw, offset):
        raw['pos'] = raw['pos'] + offset
        raw['bodies'] = raw['bodies'] + offset[:, None, :]
        return raw

    def reference(self, frames=None):
        """Trusted simulation path: current indices maintained by reset/step invariant."""
        frames = self.frame_ids if frames is None else frames
        return self._translate(self.library.lookup(self.motion_ids, frames, check=False), self.offset)

    def next_observation_frames(self):
        """Clamp lookahead within each clip, never within the concatenated tensor."""
        return torch.minimum(self.frame_ids + 1, self.library.ends[self.motion_ids] - 1)
