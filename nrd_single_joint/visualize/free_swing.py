"""
Free-swing visual validation (zero torque):
- sample an initial state
- rollout ground-truth under gravity with zero torque
- rollout neural model with the same initial state and zero torque
- plot q/qd overlays
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml

from nrd_single_joint.visualize.validate_rollout import (
    _align_2pi,
    _configure_warp,
    _load_checkpoint,
    _resolve_checkpoint_path,
    _unwrap_angle_series,
)


def _maybe_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt  # noqa: F401

        return plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required for plotting. Install it in nerd_py310, e.g.:\n"
            "  pip install matplotlib"
        ) from exc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        type=str,
        default="nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml",
        help="YAML cfg used for env/integrator settings",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved model .pt (e.g. .../nn/best_eval_model.pt)",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--out-dir", type=str, default="./data/plots/SinglePendulum_free_swing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--unwrap-angle",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="unwrap joint angle q for plotting (removes +/-pi jump)",
    )
    args = parser.parse_args()

    # clean logs
    os.environ.setdefault("NO_COLOR", "1")

    _configure_warp(quiet=True, hide_sim_deprecation=True)

    with open(args.cfg, "r") as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    from nrd_single_joint.envs.neural_environment import NeuralEnvironment

    # use just one environment for clean visualization
    env_cfg = dict(cfg["env"])
    env_cfg["num_envs"] = 1
    neural_env = NeuralEnvironment(**env_cfg, device=args.device)

    ckpt_path = _resolve_checkpoint_path(args.checkpoint)
    if str(ckpt_path) != args.checkpoint:
        print(f"Resolved checkpoint: {ckpt_path}")

    model = _load_checkpoint(str(ckpt_path), args.device)
    neural_env.set_neural_model(model)

    torch.manual_seed(args.seed)
    initial_states = torch.zeros((1, neural_env.state_dim), device=neural_env.torch_device)
    # random initial angle/velocity (bounded)
    initial_states[0, 0] = (torch.rand((), device=initial_states.device) * 2.0 - 1.0) * torch.pi
    initial_states[0, 1] = (torch.rand((), device=initial_states.device) * 2.0 - 1.0) * 2.0

    zero_action = torch.zeros((1, neural_env.action_dim), device=neural_env.torch_device)

    # rollout ground-truth
    neural_env.reset(initial_states=initial_states)
    neural_env.init_rnn(1)
    gt = torch.zeros((args.horizon + 1, 1, neural_env.state_dim), device="cpu")
    gt[0, 0, :] = initial_states.detach().cpu()
    for t in range(args.horizon):
        s = neural_env.step(zero_action, env_mode="ground-truth")
        gt[t + 1, 0, :] = s.detach().cpu()

    # rollout neural
    neural_env.reset(initial_states=initial_states)
    neural_env.init_rnn(1)
    pred = torch.zeros((args.horizon + 1, 1, neural_env.state_dim), device="cpu")
    pred[0, 0, :] = initial_states.detach().cpu()
    for t in range(args.horizon):
        s = neural_env.step(zero_action, env_mode="neural")
        pred[t + 1, 0, :] = s.detach().cpu()

    plt = _maybe_import_matplotlib()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    q_gt = gt[:, 0, 0]
    q_pred = pred[:, 0, 0]
    if args.unwrap_angle:
        shift = _align_2pi(float(q_pred[0].item()), float(q_gt[0].item()))
        q_pred_u = _unwrap_angle_series(q_pred + shift).numpy()
        q_gt_u = _unwrap_angle_series(q_gt).numpy()
    else:
        q_pred_u = q_pred.numpy()
        q_gt_u = q_gt.numpy()

    t_axis = list(range(args.horizon + 1))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t_axis, q_gt_u, label="gt q", linewidth=2)
    axes[0].plot(t_axis, q_pred_u, label="pred q", linewidth=1)
    axes[0].set_ylabel("q (rad)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_axis, gt[:, 0, 1].numpy(), label="gt qd", linewidth=2)
    axes[1].plot(t_axis, pred[:, 0, 1].numpy(), label="pred qd", linewidth=1)
    axes[1].set_xlabel("timestep")
    axes[1].set_ylabel("qd (rad/s)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"SinglePendulum free swing | horizon={args.horizon}")
    fig.tight_layout()
    fig.savefig(out_dir / "free_swing.png", dpi=180)
    plt.close(fig)

    # quick scalar error for sanity
    mse = torch.mean((pred - gt) ** 2).item()
    q_mse = torch.mean((pred[:, :, 0] - gt[:, :, 0]) ** 2).item()
    print(f"Saved plot to: {out_dir / 'free_swing.png'}")
    print(f"MSE={mse:.6f}, q_MSE={q_mse:.6f}")


if __name__ == "__main__":
    main()
