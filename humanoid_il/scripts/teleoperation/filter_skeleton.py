"""Filter recorded human landmarks causally, then reconstruct fixed-length targets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from humanoid_il.teleoperation.calibration import load_recording
from humanoid_il.teleoperation.pose import LANDMARK_NAMES
from humanoid_il.teleoperation.pose_filter import filter_motion, report_motion
from humanoid_il.teleoperation.skeleton import SEGMENT_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True, help='Original MediaPipe recording, not skeleton.npz')
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--confidence', type=float)
    p.add_argument('--cutoff-hz', type=float, default=3.)
    p.add_argument('--max-hold-s', type=float, default=.15)
    args = p.parse_args()
    if args.output.exists():
        p.error('--output must be a new directory')
    cal = json.loads(args.calibration.read_text())
    threshold = cal['confidence_threshold'] if args.confidence is None else args.confidence
    xyz, valid = load_recording(args.motion, threshold)
    with np.load(args.motion, allow_pickle=False) as data:
        stamps = np.asarray(data['timestamp_ns'], dtype=np.int64)
    arrays = filter_motion(xyz, valid, stamps, cal, args.cutoff_hz, args.max_hold_s)
    report = report_motion(arrays, stamps, cal)
    report.update(cutoff_hz=args.cutoff_hz, max_hold_s=args.max_hold_s, confidence_threshold=threshold,
                  source_motion=str(args.motion), source_calibration=str(args.calibration),
                  motion_sha256=hashlib.sha256(args.motion.read_bytes()).hexdigest(),
                  calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
                  status_codes={'missing': 0, 'measured_filtered': 1, 'held_input': 2},
                  coordinate_frame='Fixed neutral operator frame; hip-relative; X forward, Y left, Z up',
                  quaternion='wxyz local-to-neutral; proxy rotations')
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'skeleton.npz', schema_version=1, filter_schema_version=1, timestamp_ns=stamps,
                        time_s=(stamps-stamps[0])*1e-9, landmark_names=LANDMARK_NAMES, segment_names=SEGMENT_NAMES, **arrays)
    (args.output / 'diagnostics.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f"Frames: {report['frames']} | FPS: {report['observed_fps']:.2f}")
    print(f"All segments: baseline={report['baseline_complete_fraction']:.2%}, measured={report['measured_complete_fraction']:.2%}, available incl. held={report['available_complete_fraction']:.2%}")
    print(f"{'Segment':24s} {'Measured':>10s} {'Held':>10s} {'Missing':>10s} {'Raw p95':>10s} {'Filt p95':>10s} {'Pairs':>7s}")
    for name, r in report['segments'].items():
        a, b = r['unfiltered_speed_p95_deg_s'], r['filtered_speed_p95_deg_s']
        print(f"{name:24s} {r['measured_fraction']:10.2%} {r['held_fraction']:10.2%} {r['unavailable_fraction']:10.2%} " + (f"{a:10.2f} {b:10.2f}" if a is not None else '       n/a        n/a') + f" {r['matched_adjacent_pairs']:7d}")
    print('P95 angular speed in deg/s, evaluated on matched adjacent measured frames only.')
    print('Held segments are stale-input estimates, not newly observed targets.')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
