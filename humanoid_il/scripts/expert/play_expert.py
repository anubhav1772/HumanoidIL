import argparse

import traceback

from isaaclab.app import AppLauncher
from humanoid_il.scripts.expert.expert_env import add_expert_args, make_env


def main():
    parser = argparse.ArgumentParser(description="Play an exported G1 expert")
    add_expert_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    launcher = AppLauncher(args)
    # try:
    #     import torch
    #     from humanoid_il.experts.rl_expert import RLExpert

    #     env = make_env(args)
    #     expert = RLExpert(args.checkpoint, env.device, action_dim=env.num_actions)
    #     obs, _ = env.get_observations()
    #     print(f"Initial observation: {tuple(obs.shape)}")
    #     with torch.inference_mode():
    #         for step in range(args.steps):
    #             if not launcher.app.is_running():
    #                 break
    #             actions = expert(obs)
    #             obs, reward, done, _ = env.step(actions)
    #             if step % 50 == 0:
    #                 print(f"step={step} actions={tuple(actions.shape)} mean_reward={reward.mean().item():.4f} resets={done.sum().item()}")
    # finally:
    #     launcher.app.close()

    launcher = AppLauncher(args)

    try:
        import torch

        from humanoid_il.expert.rl_expert import RLExpert

        print("[DEBUG] Creating environment", flush=True)
        env = make_env(args)
        print("[DEBUG] Environment created", flush=True)

        expert = RLExpert(args.checkpoint, env.device, action_dim=env.num_actions)
        print("[DEBUG] Expert loaded", flush=True)

        obs, _ = env.get_observations()
        print(f"Initial observation: {tuple(obs.shape)}", flush=True)

        with torch.inference_mode():
            for step in range(args.steps):
                actions = expert(obs)
                obs, reward, done, _ = env.step(actions)

                if step % 50 == 0:
                    print(f"step={step}, reward={reward.mean().item():.4f}", flush=True)

    except BaseException:
        traceback.print_exc()
        raise

    else:
        launcher.app.close()


if __name__ == "__main__":
    main()

