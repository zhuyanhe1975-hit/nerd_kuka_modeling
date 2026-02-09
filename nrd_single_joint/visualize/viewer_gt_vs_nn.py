"""
OpenGL viewer that shows ground-truth (GT) and neural (NN) rollouts side-by-side.

Implementation:
- simulate GT and NN in two separate NeuralEnvironment instances (num_envs=1 each)
- copy their joint states into a 3rd render-only Environment (num_envs=2) each frame
- render with tiled OpenGL (2 columns)

Usage:
  conda activate nerd_py310
  python -m nrd_single_joint.visualize.viewer_gt_vs_nn --checkpoint ./data/trained_models/SinglePendulum/demo/nn/best_eval_model.pt
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
import yaml

from nrd_single_joint.utils import warp_utils
from nrd_single_joint.visualize.validate_rollout import (
    _configure_warp,
    _load_checkpoint,
    _resolve_checkpoint_path,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        type=str,
        default="nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml",
        help="YAML cfg used for env/integrator settings (env section).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Model checkpoint (.pt). If path doesn't exist, will auto-resolve latest timestamp run.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--render-device",
        type=str,
        default="cpu",
        help="Device for the render-only env. Use 'cpu' for max OpenGL compatibility.",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--q0", type=float, default=None, help="Initial angle (rad)")
    parser.add_argument("--qd0", type=float, default=None, help="Initial angular velocity (rad/s)")
    parser.add_argument(
        "--passive",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Use zero torque actions (recommended for sanity checking dynamics).",
    )
    parser.add_argument("--torque", type=float, default=0.0, help="Constant torque if not passive")
    parser.add_argument("--cam-pos", type=float, nargs=3, default=(4.0, 2.0, 6.0))
    parser.add_argument("--cam-front", type=float, nargs=3, default=(-0.6, -0.2, -1.0))
    args = parser.parse_args()

    os.environ.setdefault("NO_COLOR", "1")
    _configure_warp(quiet=True, hide_sim_deprecation=True)

    with open(args.cfg, "r") as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    from nrd_single_joint.envs.neural_environment import NeuralEnvironment
    from nrd_single_joint.envs.warp_sim_envs import RenderMode
    from nrd_single_joint.envs.warp_sim_envs.env_single_pendulum import SinglePendulumEnvironment
    import warp as wp

    # Resolve and load NN model
    ckpt_path = _resolve_checkpoint_path(args.checkpoint)
    if str(ckpt_path) != args.checkpoint:
        print(f"Resolved checkpoint: {ckpt_path}")
    model = _load_checkpoint(str(ckpt_path), args.device)

    # Build two simulators (GT and NN), no rendering
    env_cfg = dict(cfg["env"])
    env_cfg["num_envs"] = 1
    env_cfg["render"] = False

    env_gt = NeuralEnvironment(**env_cfg, device=args.device)
    env_nn = NeuralEnvironment(**env_cfg, device=args.device)
    env_nn.set_neural_model(model)

    # Render-only env with 2 instances (left=GT, right=NN) placed apart in world coordinates.
    # We use a CPU render env by default because CUDA/OpenGL interop may not be available on some setups.
    wp.set_device(args.render_device)
    render_env = SinglePendulumEnvironment(
        num_envs=2,
        requires_grad=False,
        device=args.render_device,
        render_mode=RenderMode.OPENGL,
        env_offset=(2.5, 0.0, 0.0),
        setup_renderer=False,
    )
    render_env.opengl_render_settings = dict(
        camera_pos=tuple(args.cam_pos),
        camera_front=tuple(args.cam_front),
    )
    render_env.setup_renderer()
    render_torch_device = warp_utils.device_to_torch(render_env.device)
    print("Viewer: left=GT, right=NN (same initial state & action). Close window or Ctrl+C to stop.")

    torch.manual_seed(args.seed)
    initial_states = torch.zeros((1, env_gt.state_dim), device=env_gt.torch_device)
    if args.q0 is None:
        initial_states[0, 0] = (torch.rand((), device=initial_states.device) * 2.0 - 1.0) * math.pi
    else:
        initial_states[0, 0] = float(args.q0)
    if args.qd0 is None:
        initial_states[0, 1] = (torch.rand((), device=initial_states.device) * 2.0 - 1.0) * 2.0
    else:
        initial_states[0, 1] = float(args.qd0)

    if args.passive:
        action = torch.zeros((1, env_gt.action_dim), device=env_gt.torch_device)
    else:
        action = torch.full((1, env_gt.action_dim), float(args.torque), device=env_gt.torch_device)

    env_gt.reset(initial_states=initial_states)
    env_nn.reset(initial_states=initial_states)
    env_gt.init_rnn(1)
    env_nn.init_rnn(1)

    try:
        for _ in range(int(args.steps)):
            # advance both
            env_gt.step(action, env_mode="ground-truth")
            env_nn.step(action, env_mode="neural")

            # compose render states: (2, state_dim) => [GT; NN]
            states_2 = torch.cat([env_gt.states, env_nn.states], dim=0)
            if states_2.device != render_torch_device:
                states_2 = states_2.to(render_torch_device)
            warp_utils.assign_states_from_torch(render_env, states_2)
            warp_utils.eval_fk(render_env.model, render_env.state)

            render_env.render()
            time.sleep(render_env.frame_dt)
    except KeyboardInterrupt:
        pass
    finally:
        render_env.close()


if __name__ == "__main__":
    main()
