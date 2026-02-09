"""
OpenGL viewer for a passive (zero-torque) SinglePendulum.

Usage:
  conda activate nerd_py310
  python -m nrd_single_joint.visualize.viewer_passive_pendulum --steps 2000
"""

from __future__ import annotations

import argparse
import math
import os

import torch
import yaml

from nrd_single_joint.visualize.validate_rollout import _configure_warp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        type=str,
        default="nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml",
        help="Use env settings from this YAML (only env section is used).",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--q0", type=float, default=None, help="Initial angle (rad)")
    parser.add_argument("--qd0", type=float, default=None, help="Initial angular velocity (rad/s)")
    args = parser.parse_args()

    os.environ.setdefault("NO_COLOR", "1")
    _configure_warp(quiet=False, hide_sim_deprecation=True)

    with open(args.cfg, "r") as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    from nrd_single_joint.envs.neural_environment import NeuralEnvironment

    env_cfg = dict(cfg["env"])
    env_cfg["num_envs"] = 1
    env_cfg["render"] = True

    neural_env = NeuralEnvironment(**env_cfg, device=args.device)

    torch.manual_seed(args.seed)
    initial_states = torch.zeros((1, neural_env.state_dim), device=neural_env.torch_device)
    if args.q0 is None:
        initial_states[0, 0] = (torch.rand((), device=initial_states.device) * 2.0 - 1.0) * math.pi
    else:
        initial_states[0, 0] = float(args.q0)
    if args.qd0 is None:
        initial_states[0, 1] = (torch.rand((), device=initial_states.device) * 2.0 - 1.0) * 2.0
    else:
        initial_states[0, 1] = float(args.qd0)

    zero_action = torch.zeros((1, neural_env.action_dim), device=neural_env.torch_device)

    neural_env.reset(initial_states=initial_states)
    neural_env.init_rnn(1)

    for _ in range(int(args.steps)):
        neural_env.step(zero_action, env_mode="ground-truth")
        neural_env.render()


if __name__ == "__main__":
    main()

