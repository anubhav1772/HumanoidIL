# M2 — Human motion retargeting (initial GMR baseline)

## Scope and reproducibility

Patch prepared against HumanoidIL `170c3681e08ce8228ef638358daff3da0a7ffc6e`.
Only new files are added. BC/DAgger, simulator config, assets and README are
unchanged. This is a kinematic preprocessing baseline, not a tracking policy.
Do not train a policy on a motion until it has been reviewed and validated.

External references:
- LAFAN1: https://github.com/ubisoft/ubisoft-laforge-animation-dataset
- GMR: https://github.com/YanjieZe/GMR (inspected revision `25f56db79ac411258b377b6d4ccba0c8ff3372ac`)
- Retargeting Matters: https://arxiv.org/abs/2510.02252

Review dataset license and access terms before downloading or redistributing.
Do not commit raw motion data or generated arrays. Existing `/datasets/` and
`outputs/` ignores are sufficient. No external assets or source code are bundled.

## 1. Apply the ZIP

From the GCP host, in the root of HumanoidIL:

```bash
unzip -l /path/to/HumanoidIL_M2_motion_retargeting.zip
unzip -n /path/to/HumanoidIL_M2_motion_retargeting.zip -d .
git status --short
```

`-n` avoids overwriting files. The repository should already have
`deployment_info.json` and the original G1 observation joint names. If your
checkout has local modifications, inspect them before integrating the patch.

## 2. Isolate dependencies

Run the CPU retargeter in a separate Python 3.10 environment. GMR's upstream
instructions recommend Python 3.10; the existing Isaac Lab 3.0 environment
uses Python 3.12 and should remain untouched. The following example assumes
Conda is already installed (otherwise use your preferred Python 3.10 venv).
Do not install HumanoidIL via setup.py into this environment: it pulls Isaac Lab.

```bash
REPO="$PWD"
GMR="$HOME/workspace/GMR"
conda create -n humanoid-motion python=3.10 -y
conda activate humanoid-motion
git clone https://github.com/YanjieZe/GMR.git "$GMR"
git -C "$GMR" checkout 25f56db79ac411258b377b6d4ccba0c8ff3372ac
python -m pip install -e "$GMR"
python -m pip install scipy matplotlib pillow
cd "$REPO"
python -m unittest discover -s tests -p test_motion_reference.py -v
```

Use the same host filesystem or bind mount if GMR runs outside Docker.
The NPZ files can subsequently be consumed inside Isaac Lab. The wrapper uses
GMR's library API, not its interactive viewer; no DISPLAY is needed for the
retargeting or skeleton GIF. No SMPL model files are required for LAFAN1 BVH.
Installation and integration have not yet been tested on the target VM.

## 3. Source data

Start with one walking sequence from the original LAFAN1 BVH archive.
Download `lafan1/lafan1.zip` from the official dataset repository following
its access and license instructions (Git LFS may be needed). Extract it
under `datasets/motion/raw/lafan1/`. Do not download the entire AMASS corpus.

```bash
find datasets/motion/raw/lafan1 -iname '*.bvh' | head
BVH=$(find datasets/motion/raw/lafan1 -iname 'walk*.bvh' -print -quit)
test -n "$BVH" && test -f "$BVH"
```

If no walking clip matches, set BVH to an actual file returned by `find`.
The loader supports the LAFAN1 skeleton conventions, not arbitrary BVH files.
It computes human global transforms with forward kinematics and converts
LAFAN1 centimetres/Y-up to metres/Z-up using GMR's existing conventions.
The wrapper independently reads frame count and frame time from the BVH
header and rejects mismatches. GMR's inspected loader returns a fixed 1.75 m
height; it is not an estimate per subject. Override with `--human-height`
only when the subject height is known. Record the assumption.

## 4. Smoke test: 90 source frames

```bash
python -m humanoid_il.scripts.motion.retarget_bvh \
    --bvh "$BVH" --max-frames 90 \
    --gmr-revision "$(git -C "$GMR" rev-parse HEAD)" \
    --output datasets/motion/retargeted/g1_walk_smoke

python -m humanoid_il.scripts.motion.visualize \
    --motion datasets/motion/retargeted/g1_walk_smoke \
    --output outputs/motion/g1_walk_smoke.gif --max-seconds 3
```

The output directory must be new. For a full clip, omit `--max-frames` and
use a fresh output path. The solver operates at the source sample cadence;
its internal iterative IK timestep is not necessarily the clip timestep.
The output is resampled to 50 Hz by default (1/policy_dt in deployment_info).

## 5. Mathematical baseline

GMR maps human body poses to robot body targets using body correspondence,
scale factors, and position/orientation offsets. A conceptual differential
IK step minimizes a weighted task-space residual with damping and joint
configuration constraints. GMR uses its own two-stage task configuration;
this patch does not alter that algorithm or claim a new method.

The output generalized pose is `[root translation, root quaternion, 29 hinges]`.
The wrapper obtains hinge indices and names directly from the MuJoCo model
and reorders to HumanoidIL's Isaac observation joint order, never assuming
that actuator, qpos and Isaac tensor ordering are identical.

Use linear interpolation for translations and bounded hinge positions and
SLERP for the root quaternion. Quaternion signs are made continuous. Sample
at `t_k = k / 50` within the source time interval; no extrapolation. Linear
and joint velocities use central differences (one-sided at endpoints). Root
angular velocity is calculated from the SO(3) logarithm of relative world
rotations, not component-wise quaternion differentiation. These derivatives
are kinematic estimates; no filtering or dynamic feasibility optimization is
applied. Large rotation increments approaching pi need separate inspection.

## 6. Motion format for M3

Each clip directory contains `reference.npz`, `skeletons.npz`, `metadata.json`
and `audit.json`. The reference format is `humanoidil_g1_motion_v1`:

| Key | Shape | Convention |
|---|---|---|
| format | scalar string | schema version |
| fps | scalar float64 | Hz |
| joint_names | (29,) Unicode | Isaac observation joint order |
| root_pos_w | (T,3) float32 | world metres |
| root_quat_wxyz | (T,4) float32 | body-to-world wxyz |
| joint_pos | (T,29) float32 | absolute radians, not normalized actions |
| root_lin_vel_w | (T,3) float32 | world m/s |
| root_ang_vel_w | (T,3) float32 | world rad/s |
| joint_vel | (T,29) float32 | rad/s |

```python
from humanoid_il.motion.reference import load_reference
motion = load_reference('datasets/motion/retargeted/g1_walk_smoke/reference.npz')
```

`load_reference` validates the schema and optionally exact joint ordering.
NPZ loading does not require pickle. `skeletons.npz` stores source human
joint positions with parent indices at original fps and resampled robot body
positions with parent indices at target fps. The GIF uses a common metric
scale but removes horizontal pelvis translation separately for both actors
so local poses are visible. It is not a mesh render or an assessment of
global trajectory alignment.

`audit.json` includes source solver residuals, root-height range, joint speed
and segment speed violations using `deployment_info.json`, and position
violations against GMR's MJCF hinge bounds if all hinges are limited. The
weighted IK residual is not a physical error in metres. Joint limits of the
actual Isaac USD must be verified separately. Metadata captures file hashes
of the source, MJCF XML (not its external mesh dependencies), IK config and
deployment snapshot, and the user-supplied GMR revision. A nonzero violation
is reported, never silently clipped. An all-zero violation count does not
prove dynamic feasibility, lack of collisions or valid contacts.

## 7. Acceptance criteria and next work

- Run CPU unit tests, then one real BVH smoke test.
- Inspect skeletons, residuals, limits, root orientation and foot height.
- Add an Isaac Lab kinematic reference player using the actual G1 USD,
  writing root/joint states with named mapping; compare body FK to MJCF.
- Add contact/sliding/penetration metrics using actual foot geometry and
  motion-quality thresholds; reject or repair invalid clips.
- Test walking, running, turning, crouching and upper-body motions before
  batch ingestion. Preserve source/subject split provenance for M3.
- Build a multi-clip reference library and a reference-conditioned PPO task.
  Train the privileged teacher only after reference validation.

The current stage intentionally does not include Isaac playback, contact
correction, batch dataset management, SMPL ingestion, RL or hardware control.
Suggested Git commits: `feat(motion): add G1 reference trajectory schema and preprocessing`,
then `feat(retargeting): integrate GMR BVH baseline and headless visualization`.
