"""Preview and benchmark CPU human pose estimation from a local webcam."""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from humanoid_il.teleoperation.mediapipe_estimator import MediaPipeEstimator
from humanoid_il.teleoperation.pose import CONNECTIONS
from humanoid_il.teleoperation.recording import PoseRecorder


def draw(frame, pose, threshold):
    import cv2

    if pose is None:
        return
    h, w = frame.shape[:2]
    xy = pose.image_xyz[:, :2]
    valid = pose.valid_joints(threshold) & (xy >= 0).all(axis=1) & (xy <= 1).all(axis=1)
    pixels = np.rint(np.clip(xy, 0, 1) * [w-1, h-1]).astype(int)
    for a, b in CONNECTIONS:
        if valid[a] and valid[b]:
            cv2.line(frame, tuple(pixels[a]), tuple(pixels[b]), (0, 220, 0), 2)
    for i in np.flatnonzero(valid):
        cv2.circle(frame, tuple(pixels[i]), 4, (0, 220, 255), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--confidence', type=float, default=0.5)
    p.add_argument('--frames', type=int, default=0, help='Stop after N post-warmup frames; 0 runs until quit')
    p.add_argument('--warmup', type=float, default=0.0, help='Seconds of live preview before recording and benchmarking begin')
    p.add_argument('--no-display', action='store_true')
    p.add_argument('--record', type=Path, help='New .npz file; saves landmarks, not RGB images')
    args = p.parse_args()
    if args.frames < 0 or min(args.width, args.height, args.fps) <= 0 or not 0 <= args.confidence <= 1:
        p.error('Invalid frame count, capture settings or confidence')
    if not math.isfinite(args.warmup) or args.warmup < 0:
        p.error('--warmup must be a finite, non-negative number of seconds')
    if args.record and (args.record.exists() or args.record.suffix != '.npz'):
        p.error('--record must be a new .npz file')
    import cv2

    estimator = MediaPipeEstimator(args.model, args.confidence)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    recorder = PoseRecorder() if args.record else None
    latencies, timestamps = [], []
    detections = 0
    warmup_start = None
    warmup_ns = int(args.warmup * 1e9)
    started = False
    last_countdown = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open /dev/video{args.camera}')
        for prop, value in [(cv2.CAP_PROP_FRAME_WIDTH, args.width), (cv2.CAP_PROP_FRAME_HEIGHT, args.height), (cv2.CAP_PROP_FPS, args.fps)]:
            cap.set(prop, value)
        print('Negotiated camera:', cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS), flush=True)
        while not args.frames or len(latencies) < args.frames:
            ok, frame = cap.read()
            stamp = time.monotonic_ns()
            if not ok:
                raise RuntimeError('Camera frame acquisition failed')
            start = time.perf_counter_ns()
            pose = estimator.estimate(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), stamp)
            ms = (time.perf_counter_ns() - start) / 1e6

            # Start the countdown with the first successfully acquired and processed frame.
            # Keep inference and preview active, but exclude warmup frames from all metrics.
            if warmup_start is None:
                warmup_start = stamp
            remaining_ns = max(0, warmup_ns - (stamp - warmup_start))
            warming_up = remaining_ns > 0
            if warming_up:
                seconds_left = math.ceil(remaining_ns / 1e9)
                if seconds_left != last_countdown:
                    print(f'Warmup: {seconds_left}s remaining', flush=True)
                    last_countdown = seconds_left
            else:
                if not started:
                    print('Recording started' if recorder is not None else 'Benchmark started', flush=True)
                    started = True
                timestamps.append(stamp)
                latencies.append(ms)
                detections += pose is not None
                if recorder is not None:
                    recorder.append(stamp, pose, ms)

            if not args.no_display:
                draw(frame, pose, args.confidence)
                n = len(timestamps)
                rate = (n-1)*1e9/(stamp-timestamps[0]) if n > 1 and stamp > timestamps[0] else 0.0
                status = 'pose detected' if pose is not None else 'NO POSE'
                cv2.putText(frame, f'{rate:.1f} FPS | {ms:.1f} ms | {status}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
                if warming_up:
                    label = f'GET READY: {seconds_left}s'
                    color = (0, 255, 255)
                else:
                    count = f'{n}/{args.frames}' if args.frames else str(n)
                    label = f'{"REC" if recorder is not None else "BENCHMARK"} | Frames: {count}'
                    color = (0, 0, 255) if recorder is not None else (0, 220, 0)
                cv2.putText(frame, label, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
                cv2.imshow('HumanoidIL M4.1 - Human pose', frame)
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        estimator.close()
        if not args.no_display:
            cv2.destroyAllWindows()
        if latencies:
            n = len(latencies)
            rate = (n-1)*1e9/(timestamps[-1]-timestamps[0]) if n > 1 and timestamps[-1] > timestamps[0] else 0.0
            print(f'Frames={n}, observed FPS={rate:.2f}, detections={detections/n:.1%}, processing p50={np.median(latencies):.2f} ms, p95={np.percentile(latencies, 95):.2f} ms')
            if recorder is not None:
                args.record.parent.mkdir(parents=True, exist_ok=True)
                recorder.save(args.record)
                print(f'Saved {args.record}')
        elif recorder is not None:
            print('No post-warmup frames captured; no recording saved.', flush=True)


if __name__ == '__main__':
    main()
