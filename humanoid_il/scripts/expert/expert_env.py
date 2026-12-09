from pathlib import Path


def add_expert_args(parser):
    parser.add_argument("--task", default="g1_loco")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/g1/expert/policy.pt"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--clean", action="store_true", help="Disable observation noise, pushes and joint-reset randomization")


def make_env(args, visualizer_cfgs=None):
    # Called only after AppLauncher starts Isaac Sim.
    import humanoid_il.envs  # task registration
    from humanoid_il.utils.task_registry import task_registry

    if args.num_envs <= 0 or args.steps <= 0:
        raise ValueError("num_envs and steps must be positive")
    cfg, _ = task_registry.get_cfgs(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.scene.seed = args.seed
    if visualizer_cfgs is not None:
        cfg.sim.visualizer_cfgs = visualizer_cfgs
    if getattr(args, "velocity", None) is not None:
        import math
        for name, value in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), args.velocity):
            low, high = getattr(cfg.commands.ranges, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Fixed command {name}={value} is outside [{low}, {high}]")
            setattr(cfg.commands.ranges, name, (value, value))
        cfg.commands.heading_command = False
        cfg.commands.rel_heading_envs = 0.0
        cfg.commands.rel_standing_envs = 0.0
        # Keep the original whole-body commands and resampling interval.
    if getattr(args, "device", None) is not None:
        cfg.device = args.device
    if args.clean:
        cfg.noise.add_noise = False
        cfg.domain_rand.events.push_robot = None
        cfg.domain_rand.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        cfg.domain_rand.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    if args.headless:
        cfg.commands.debug_vis = False
        cfg.wb_commands.debug_vis = False
    env_class = task_registry.get_task_class(args.task)
    return env_class(cfg, args.headless)
