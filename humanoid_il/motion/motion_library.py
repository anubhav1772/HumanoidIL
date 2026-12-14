"""Packed, device-resident G1 references; original frame indices, wxyz quaternions."""
import json
from pathlib import Path

import numpy as np
import torch

from humanoid_il.motion.reference import load_reference, reorder, sha256
from humanoid_il.motion.tracking import TRACK_BODIES


MANIFEST_FORMAT = 'humanoidil_motion_library_v1'


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


class MotionLibrary:
    """Load once, query batched tensors on CPU/CUDA. Crops use [start, end)."""

    def __init__(self, manifest, device='cpu', joint_names=None, episode_steps=200):
        self.episode_steps = _integer(episode_steps, 'episode_steps', 1)
        self.manifest = Path(manifest).resolve()
        spec = json.loads(self.manifest.read_text())
        if not isinstance(spec, dict) or spec.get('format') != MANIFEST_FORMAT:
            raise ValueError('Invalid motion library manifest format')
        entries = spec.get('motions')
        if not isinstance(entries, list) or not entries:
            raise ValueError('Manifest must contain a nonempty motions list')
        self.fps = 50.0
        self.joint_names = tuple(joint_names) if joint_names is not None else None
        self.body_names = TRACK_BODIES
        self.clips, parts, offsets, starts, ends = [], {}, [], [], []
        names, selections, model_hashes = set(), set(), set()
        total = 0
        max_span = 0.
        for entry in entries:
            if not isinstance(entry, dict) or not set(entry) <= {'name', 'path', 'start_frame', 'end_frame'}:
                raise ValueError('Invalid motion entry or unknown entry field')
            name, path = entry.get('name'), entry.get('path')
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError('Motion names must be nonempty and unique')
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f'{name}: expected bundle path')
            names.add(name)
            bundle = (self.manifest.parent / path).resolve()
            ref_path, skel_path = bundle / 'reference.npz', bundle / 'skeletons.npz'
            ref = load_reference(ref_path)
            if not np.isclose(float(ref['fps']), self.fps, rtol=0, atol=1e-6):
                raise ValueError(f'{name}: expected 50 Hz, no implicit resampling')
            n = len(ref['joint_pos'])
            start = _integer(entry.get('start_frame', 0), 'start_frame')
            end = _integer(entry.get('end_frame', n), 'end_frame', 1)
            if end > n or end - start < self.episode_steps + 1:
                raise ValueError(f'{name}: crop must be within the clip and contain at least episode_steps + 1 frames')
            selection = (bundle, start, end)
            if selection in selections:
                raise ValueError(f'{name}: duplicate bundle crop')
            selections.add(selection)
            if self.joint_names is None:
                self.joint_names = tuple(ref['joint_names'].tolist())
            with np.load(skel_path, allow_pickle=False) as skel:
                body_names = skel['robot_names'].tolist()
                bodies = skel['robot_pos_w']
                fps = skel['robot_fps']
                if (not isinstance(body_names, list) or not all(isinstance(b, str) for b in body_names)
                        or len(set(body_names)) != len(body_names) or not set(self.body_names) <= set(body_names)
                        or bodies.shape != (n, len(body_names), 3) or bodies.dtype.kind != 'f'
                        or not np.isfinite(bodies).all() or fps.shape != ()
                        or not np.isclose(float(fps), self.fps, rtol=0, atol=1e-6)):
                    raise ValueError(f'{name}: invalid or mismatched FK skeleton')
                bodies = bodies[:, [body_names.index(b) for b in self.body_names]]
            arrays = dict(pos=ref['root_pos_w'], quat=ref['root_quat_wxyz'],
                          vel=np.concatenate((ref['root_lin_vel_w'], ref['root_ang_vel_w']), axis=1),
                          joint_pos=reorder(ref['joint_pos'], ref['joint_names'], self.joint_names),
                          joint_vel=reorder(ref['joint_vel'], ref['joint_names'], self.joint_names), bodies=bodies)
            for key, value in arrays.items():
                value = np.ascontiguousarray(value[start:end], dtype=np.float32)
                if not np.isfinite(value).all():
                    raise ValueError(f'{name}: nonfinite float32 {key}')
                if key == 'quat':
                    value = value / np.linalg.norm(value, axis=-1, keepdims=True)
                parts.setdefault(key, []).append(value)
            metadata_path = bundle / 'metadata.json'
            model_hash = None
            if metadata_path.exists():
                model_hash = json.loads(metadata_path.read_text()).get('gmr_model_sha256')
                if model_hash is not None:
                    if not isinstance(model_hash, str) or len(model_hash) != 64 or any(c not in '0123456789abcdef' for c in model_hash):
                        raise ValueError(f'{name}: invalid model hash')
                    model_hashes.add(model_hash)
            if len(model_hashes) > 1:
                raise ValueError('Motion bundles use different GMR robot model hashes')
            offsets.append(total)
            starts.append(start)
            ends.append(end)
            total += end - start
            max_span = max(max_span, float(np.ptp(arrays['pos'][start:end, :2], axis=0).max()))
            self.clips.append(dict(id=len(self.clips), name=name, path=path, start_frame=start, end_frame=end,
                                   frames=end-start, valid_starts=end-start-self.episode_steps,
                                   reference_sha256=sha256(ref_path), skeleton_sha256=sha256(skel_path),
                                   gmr_model_sha256=model_hash))
        self.num_motions, self.total_frames = len(self.clips), total
        self.data = {key: torch.as_tensor(np.concatenate(values, axis=0), device=device) for key, values in parts.items()}
        self.device = self.data['pos'].device  # resolve 'cuda' to its actual device index
        self.offsets = torch.tensor(offsets, dtype=torch.long, device=self.device)
        self.starts = torch.tensor(starts, dtype=torch.long, device=self.device)
        self.ends = torch.tensor(ends, dtype=torch.long, device=self.device)
        self.lengths = self.ends - self.starts
        self.valid_start_counts = self.lengths - self.episode_steps
        self.max_xy_span = max_span

    def _indices(self, ids, name):
        if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.device != self.device or ids.ndim != 1:
            raise ValueError(f'{name} must be a 1D torch.long tensor on {self.device}')

    def _motion_ids(self, ids):
        self._indices(ids, 'motion_ids')
        if ((ids < 0) | (ids >= self.num_motions)).any():
            raise IndexError('Motion ID out of bounds')

    def sample_starts(self, motion_ids, generator=None):
        """Uniform valid original frame within each specified motion."""
        self._motion_ids(motion_ids)
        return self._sample_starts(motion_ids, generator)

    def _sample_starts(self, motion_ids, generator):
        u = torch.rand(motion_ids.shape, device=self.device, dtype=torch.float64, generator=generator)
        return self.starts[motion_ids] + (u * self.valid_start_counts[motion_ids]).long()

    def sample_windows(self, count, generator=None):
        """Uniform over motions, then uniform over valid starts (not over all frames)."""
        count = _integer(count, 'count')
        ids = torch.randint(self.num_motions, (count,), device=self.device, generator=generator)
        return ids, self._sample_starts(ids, generator)

    def lookup(self, motion_ids, frame_ids, *, check=True):
        """Return batched tracking states. check=False only for proven in-range indices.

        Checked mode synchronizes the device to report bounds errors. The trusted
        path avoids host synchronization and is intended for future simulation loops.
        """
        self._indices(motion_ids, 'motion_ids')
        self._indices(frame_ids, 'frame_ids')
        if motion_ids.shape != frame_ids.shape:
            raise ValueError('motion_ids and frame_ids must have identical shapes')
        if check:
            self._motion_ids(motion_ids)
            if ((frame_ids < self.starts[motion_ids]) | (frame_ids >= self.ends[motion_ids])).any():
                raise IndexError('Frame outside selected motion crop')
        packed = self.offsets[motion_ids] + frame_ids - self.starts[motion_ids]
        return {key: value[packed] for key, value in self.data.items()}

    def validate_joint_limits(self, limits, tolerance=1e-4):
        """One-time check against simulator hard limits in library joint order."""
        limits = torch.as_tensor(limits, device=self.device, dtype=torch.float32)
        if (limits.shape != (29, 2) or not torch.isfinite(limits).all()
                or (limits[:, 0] > limits[:, 1]).any() or not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError('Invalid joint limits or tolerance')
        q = self.data['joint_pos']
        bad = ((q < limits[:, 0] - tolerance) | (q > limits[:, 1] + tolerance)).any(dim=1)
        if bad.any():
            frame = int(bad.nonzero()[0, 0].item())
            clip_id = int(torch.searchsorted(self.offsets, frame, right=True).item()) - 1
            original = frame - int(self.offsets[clip_id].item()) + self.clips[clip_id]['start_frame']
            raise ValueError(f"{self.clips[clip_id]['name']}: hard joint limit violation at frame {original}")

    def summary(self):
        tensors = [*self.data.values(), self.offsets, self.starts, self.ends, self.lengths, self.valid_start_counts]
        return dict(format=MANIFEST_FORMAT, device=str(self.device), fps=self.fps, episode_steps=self.episode_steps,
                    num_motions=self.num_motions, total_frames=self.total_frames,
                    packed_tensor_bytes=sum(t.numel() * t.element_size() for t in tensors),
                    max_xy_span_m=self.max_xy_span, joint_names=list(self.joint_names), body_names=list(self.body_names),
                    all_model_hashes_known=all(c['gmr_model_sha256'] is not None for c in self.clips), clips=self.clips)
