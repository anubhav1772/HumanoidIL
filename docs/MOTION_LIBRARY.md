# M3.2.1 — GPU-compatible motion library

A standalone data layer for reference-conditioned G1 tracking. This does **not** change the existing single-motion environment, policy, PPO runner, reward, or periodic video code. The next milestone will connect the library to per-environment motion IDs and RSI.

## Input contract

Use existing GMR bundles containing `reference.npz` (format `humanoidil_g1_motion_v1`) and `skeletons.npz`. The library reuses the existing reference validator, requires 50 Hz, remaps all 29 joints and the five `TRACK_BODIES` by name, checks finite values and skeleton shape/rate, and normalizes wxyz root quaternions. If `metadata.json` provides a GMR model SHA-256, known hashes must agree; missing hashes are reported, not proof of model identity. This is structural validation, not a new FK audit or physical-feasibility test. Select crops using the earlier motion audits. Actual Isaac joint-limit and RSI readback checks remain required at environment integration.

Create a local manifest at `datasets/motion/library.json`. Paths are relative to the manifest's directory (absolute paths are also supported). IDs are zero-based in manifest order. Names must be unique; identical bundle/crop pairs are rejected. Different crops of one bundle are permitted but are not distinct source motions. `end_frame` is exclusive. Omit it to use the entire clip; `start_frame` defaults to zero. Example (adjust the second directory/crop to an actual audited bundle):

```json
{
  "format": "humanoidil_motion_library_v1",
  "motions": [
    {"name": "walk1_subject2", "path": "retargeted/g1_walk1_subject2", "start_frame": 0, "end_frame": 950},
    {"name": "walk1_subject5", "path": "retargeted/g1_walk1_subject5"}
  ]
}
```

Keep this local manifest, references, skeletons and inspection reports under ignored `datasets/` or `outputs/`. LAFAN1 licensing restrictions remain unchanged. No reference data are included in this patch.

## Packing and sampling

A clip i has original crop `[start_i, end_i)`, length L_i = end_i - start_i, and packed offset O_i = sum of all preceding lengths. For source frame k, the global packed index is `O_i + k - start_i`. Each field is stored in one contiguous float32 tensor, with no padding or interpolation. The fields match `tracking.py`: `pos [F,3]`, `quat [F,4]`, `vel [F,6]` (world linear then angular), `joint_pos [F,29]`, `joint_vel [F,29]`, `bodies [F,5,3]`. F is total cropped frames. Payload is 344 bytes per frame, plus 40 bytes per clip for indexing tensors; allocator overhead, transient CPU arrays, model and physics allocations are excluded.

For H transitions, an episode needs H+1 reference states. Start frame k is valid exactly when `start_i <= k` and `k+H < end_i`. Each clip must contain at least H+1 frames. `sample_windows` samples uniformly over clip IDs, then uniformly over each clip's valid start range. This differs from sampling uniformly across all frames (which favors longer clips). `sample_starts` samples within specified motion IDs. A caller-provided device-local `torch.Generator` supports reproducible sampling on the same device/software. CPU and CUDA random sequences need not match.

```python
import torch
from humanoid_il.motion.motion_library import MotionLibrary

library = MotionLibrary('datasets/motion/library.json', device='cuda:0', episode_steps=200)
generator = torch.Generator(device=library.device).manual_seed(42)
motion_ids, frame_ids = library.sample_windows(2048, generator)
current = library.lookup(motion_ids, frame_ids)
target = library.lookup(motion_ids, frame_ids + 1)
assert target['joint_pos'].shape == (2048, 29)
```

All queried tensors are already device-resident. No NPZ reads occur during sampling or lookup. The default checked lookup rejects negative IDs and cross-clip indexing; its bounds checks synchronize the device. Only after the environment proves its indexing invariants may it use `lookup(..., check=False)` in the hot path. Never increment an episode beyond its terminal frame. No looping or automatic clamping is performed.

When integrating with Isaac, pass the actual articulation joint names as `joint_names=list(robot.data.joint_names)` rather than relying on the first reference order, and call `library.validate_joint_limits(limits)` with `[29,2]` hard limits in this same order. The library returns original reference-world coordinates, not scene-world coordinates. The future environment must compute per-env origin/XY offsets at RSI and add them consistently to root and body positions. Velocities and rotations remain in the original world orientation. `max_xy_span` is a crop-based input to environment spacing design, not proof of collision isolation.

## Smoke test (no Isaac Sim launch)

```bash
python -m unittest discover -s tests -p 'test_motion_library.py' -v
python -m humanoid_il.scripts.motion.inspect_motion_library \
    --manifest datasets/motion/library.json --episode-steps 200 \
    --sample-count 2048 --device cuda:0 \
    --output outputs/motion/library_inspection.json
```

Use `--device cpu` on a CPU-only machine; omit `--output` to print the report only, or choose a fresh output filename. The CLI validates all input bundles, samples starts, queries current/next/terminal states, and reports clip sizes, crop boundaries, valid start counts, model/array hashes, joint/body order, packed tensor bytes, sample histogram and batch shapes. It does not measure simulator tracking performance or certify dynamic feasibility.

Tests cover unequal crop lengths, permuted named joints and bodies, explicit simulator ordering, exact terminal boundaries, invalid inputs, uniform motion sampling, reproducibility, the existing 214-feature observation contract, and joint-limit validation. CUDA test runs when available. For M3.2.2, keep per-env `motion_ids` and original `frame_ids` on the simulation device and sample on reset only; the current M3.1 CLI remains unchanged.
