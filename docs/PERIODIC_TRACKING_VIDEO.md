# Periodic tracking video during PPO

Enable `--video-interval 100` in `train_tracking.py --mode train`. It creates N training robots plus one dedicated evaluation robot in the same PhysX scene. PPO still receives exactly N observations, actions, rewards, dones and metric rows. The spare robot is never in PPO storage. Its extra simulation work and resets can change timing and the RNG sequence compared with a run without video.

At every 100 **completed PPO iterations** (not episodes), the trainer saves the exact current checkpoint (zero-based `model_99.pt`, `model_199.pt`, etc.) and freezes a copy of the deterministic actor. It initializes the evaluation robot to a legal random reference frame using a reproducible seed derived from the run seed and completed iteration. It rolls out alongside subsequent training steps, captures actual pre-reset states, commands, reference and contact diagnostics, then renders one side-by-side MP4. A failed episode is not retried; the terminal state is included. Existing regular checkpoint saving is unchanged. Final evaluation is also recorded if not already scheduled; pending recordings are drained after learning without optimizer updates. Reported total physics ticks include these final evaluation ticks.

Example inside Isaac Lab Docker (after extracting resume/visualization and periodic-video patches on the host):

```bash
python -u -m humanoid_il.scripts.motion.train_tracking \
    --mode train --motion datasets/motion/retargeted/g1_walk1_subject2 \
    --start-frame 0 --end-frame 950 --episode-steps 200 \
    --num-envs 32 --iterations 10 --seed 42 \
    --logger wandb --wandb-project HumanoidIL-MotionTracking \
    --video-interval 10 --video-model ../GMR/assets/unitree_g1/g1_mocap_29dof.xml \
    --run-name video_smoke --output outputs/motion/tracking_ppo --visualizer none
```

The production configuration uses `--num-envs 2048 --video-interval 100`. Resume is supported; cadence follows global completed iteration numbers. With 24 rollout steps per iteration, the interval must allow at least `episode_steps` transitions. `--video-start-frame 380` overrides the random start for controlled checkpoint comparisons. Default video FPS is 25 (recording is 50 Hz); `--video-fps 50` preserves every sample.

Videos and synchronized NPZ recordings are saved in `<run>/videos/iter_000100/`, etc. `video_status.json` and `render.log` document rendering success/failure. W&B logs `Evaluation/video` and `Evaluation/checkpoint_iteration`, `Evaluation/start_frame`, `Evaluation/steps`, `Evaluation/completed`. The media is logged at the iteration when rendering completes, which can be several iterations after the checkpoint. W&B upload errors are reported separately; the local MP4 is preserved.

Rendering is synchronous at an iteration boundary using a separate MuJoCo Python process (no Isaac rendering, no second PhysX scene). The default is `MUJOCO_GL=egl`; `--video-gl osmesa` is an alternative if supported by the container. Install missing `mujoco`, `imageio`, `imageio-ffmpeg`, `pillow` into the Isaac Lab environment if necessary; EGL or OSMesa system libraries must be available. Rendering failure is nonfatal and the saved NPZ can be rendered on a laptop with `visualize_tracking.py`. Video captures a single diagnostic episode, not a statistically representative benchmark; keep the existing 64-env deterministic evaluation for metrics. No extra task reward, observation or PPO hyperparameter changes. CPU tests mock the physics environment; real Isaac Lab/EGL/W&B integration requires a GCP smoke test.
