"""Reconstruct calibrated skeletons from a pose recording, without a camera."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from humanoid_il.teleoperation.calibration import load_recording
from humanoid_il.teleoperation.pose import LANDMARK_NAMES
from humanoid_il.teleoperation.skeleton import SEGMENT_NAMES, diagnostics, reconstruct


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    p.add_argument('--confidence', type=float, help='Override calibration confidence threshold')
    args = p.parse_args()
    if args.output.exists():
        p.error('--output must be a new directory')
    cal = json.loads(args.calibration.read_text())
    threshold = cal['confidence_threshold'] if args.confidence is None else args.confidence
    xyz, valid = load_recording(args.motion, threshold)
    with np.load(args.motion, allow_pickle=False) as data:
        stamps = np.asarray(data['timestamp_ns'], dtype=np.int64)
    arrays = reconstruct(xyz, valid, cal)
    report = diagnostics(arrays, cal)
    report.update(confidence_threshold=threshold, duration_s=float((stamps[-1] - stamps[0]) * 1e-9),
                  observed_fps=float((len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0])),
                  source_motion=str(args.motion), source_calibration=str(args.calibration),
                  motion_sha256=hashlib.sha256(args.motion.read_bytes()).hexdigest(),
                  calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
                  coordinate_frame='Fixed neutral operator frame; hip-relative; X forward, Y left, Z up',
                  quaternion='wxyz local-to-neutral; proxy rotations, not BVH/SMPL axes')
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'skeleton.npz', schema_version=1, timestamp_ns=stamps,
                        time_s=(stamps - stamps[0]) * 1e-9, landmark_names=LANDMARK_NAMES,
                        segment_names=SEGMENT_NAMES, **arrays)
    (args.output / 'diagnostics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"Frames: {report['frames']} | FPS: {report['observed_fps']:.2f} | all segments valid: {report['all_segments_valid_fraction']:.2%}")
    print(f"{'Bone':24s} {'Valid %':>10s} {'Raw MAE mm':>12s} {'Fixed max mm':>14s}")
    for name, row in report['bones'].items():
        raw, fixed = row['raw_length_mae_mm'], row['corrected_length_max_error_mm']
        print(f"{name:24s} {row['valid_fraction']:10.2%} " + (f'{raw:12.3f} {fixed:14.6f}' if raw is not None else '         n/a            n/a'))
    print(f"{'Segment':24s} {'Valid %':>10s} {'Step p95 deg':>14s}")
    for name, row in report['segments'].items():
        angle = row['step_angle_p95_deg']
        print(f"{name:24s} {row['valid_fraction']:10.2%} " + (f'{angle:14.3f}' if angle is not None else '           n/a'))
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
