"""
Visual validation for SinglePendulum:
- loads a trained checkpoint
- runs rollout eval on a dataset
- plots predicted vs ground-truth trajectories (q, qd)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml


def _configure_warp(quiet: bool = True, hide_sim_deprecation: bool = True):
    import warp as wp

    wp.config.quiet = bool(quiet)
    wp.config.verbose = not bool(quiet)

    if hide_sim_deprecation:
        import warp.utils as wputils

        real_warn = wputils.warn

        def filtered_warn(message, category=None, stacklevel=1):
            try:
                msg = str(message)
            except Exception:
                msg = ""
            if category is DeprecationWarning and "warp.sim" in msg:
                return
            return real_warn(message, category=category, stacklevel=stacklevel)

        wputils.warn = filtered_warn

    wp.init()

def _pick_latest(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def _resolve_checkpoint_path(checkpoint_arg: str) -> Path:
    p = Path(checkpoint_arg)
    if p.exists():
        return p

    # If a run directory was provided, try common filenames.
    if p.is_dir():
        for name in ["best_eval_model.pt", "best_valid_demo_valid_model.pt", "final_model.pt"]:
            candidate = p / "nn" / name
            if candidate.exists():
                return candidate

    # Common case: user gave a "stable" logdir, but training created a timestamp subfolder.
    # Example:
    #   ./data/trained_models/.../demo/nn/best_eval_model.pt   (doesn't exist)
    # but actual:
    #   ./data/trained_models/.../demo/<timestamp>/nn/best_eval_model.pt
    if p.name == "best_eval_model.pt" and p.parent.name == "nn":
        base = p.parent.parent  # .../demo
        if base.exists() and base.is_dir():
            candidates = sorted(base.glob("*/nn/best_eval_model.pt"))
            latest = _pick_latest(candidates)
            if latest is not None:
                return latest

    # Fallback: search in the parent subtree (kept small for speed)
    search_root = p
    if "data" in p.parts:
        # start at ./data if present in the given path
        idx = p.parts.index("data")
        search_root = Path(*p.parts[: idx + 1])
    elif p.parent.exists():
        search_root = p.parent
    else:
        search_root = Path(".")

    candidates = list(search_root.glob("**/nn/best_eval_model.pt"))
    latest = _pick_latest(candidates)
    if latest is not None:
        return latest

    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_arg}\n"
        f"Tried auto-resolving under: {search_root}\n"
        f"Tip: run `find ./data/trained_models -name best_eval_model.pt | sort` to locate one."
    )


def _load_checkpoint(checkpoint_path: str, device: str) -> torch.nn.Module:
    # This repo saves whole model objects (not just state_dict). Newer PyTorch versions
    # may default to weights_only=True, which blocks unpickling custom classes.
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, (list, tuple)) and len(ckpt) >= 1:
        model = ckpt[0]
    else:
        model = ckpt
    if not hasattr(model, "to"):
        raise RuntimeError(f"Unexpected checkpoint format at: {checkpoint_path}")
    model.to(device)
    model.eval()
    return model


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


def _align_2pi(pred_q0: float, gt_q0: float) -> float:
    """Return a 2pi shift for pred to match gt at t=0."""
    two_pi = 2.0 * 3.141592653589793
    k = round((pred_q0 - gt_q0) / two_pi)
    return -k * two_pi


def _unwrap_angle_series(angle: "torch.Tensor") -> "torch.Tensor":
    """Unwrap [-pi, pi] wrapped angles for plotting continuity."""
    import numpy as np

    a = angle.detach().cpu().numpy()
    a = np.unwrap(a, discont=np.pi)
    return torch.from_numpy(a)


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
    parser.add_argument("--dataset", type=str, default=None, help="Override eval dataset path")
    parser.add_argument("--horizon", type=int, default=None, help="Override rollout horizon")
    parser.add_argument("--num-traj", type=int, default=16, help="Number of trajectories to plot")
    parser.add_argument("--out-dir", type=str, default="./data/plots/SinglePendulum")
    parser.add_argument("--no-warp-quiet", action="store_true", help="Do not quiet Warp logs")
    parser.add_argument(
        "--unwrap-angle",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="unwrap joint angle q for plotting (removes +/-pi jump)",
    )
    args = parser.parse_args()

    _configure_warp(quiet=not args.no_warp_quiet, hide_sim_deprecation=True)

    # no ANSI colors for cleaner logs
    os.environ.setdefault("NO_COLOR", "1")

    with open(args.cfg, "r") as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    dataset_path = args.dataset or cfg["algorithm"]["eval"].get("dataset_path") or cfg["algorithm"]["dataset"]["train_dataset_path"]
    if dataset_path is None:
        raise RuntimeError("No dataset path found in cfg; pass --dataset.")

    horizon = args.horizon or int(cfg["algorithm"]["eval"].get("rollout_horizon", 10))
    num_envs = int(min(cfg["env"].get("num_envs", args.num_traj), args.num_traj))
    num_traj = int(num_envs)  # keep single round for simpler plotting

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = _resolve_checkpoint_path(args.checkpoint)
    if str(ckpt_path) != args.checkpoint:
        print(f"Resolved checkpoint: {ckpt_path}")

    model = _load_checkpoint(str(ckpt_path), args.device)

    from nrd_single_joint.envs.neural_environment import NeuralEnvironment
    from nrd_single_joint.utils.evaluator import NeuralSimEvaluator

    env_cfg = dict(cfg["env"])
    env_cfg["num_envs"] = num_envs
    neural_env = NeuralEnvironment(**env_cfg, device=args.device)
    neural_env.set_neural_model(model)

    evaluator = NeuralSimEvaluator(neural_env, hdf5_dataset_path=dataset_path, eval_horizon=horizon, device=args.device)
    evaluator.update_eval_horizon(horizon)

    # Run rollout eval (dataset provides target next_states)
    next_states_diff, rollouts, error_stats = evaluator.evaluate_action_mode(
        num_traj=num_traj,
        eval_mode="rollout",
        env_mode="neural",
        trajectory_source="dataset",
        passive=False,
        render=False,
        progress=False,
    )

    rollout_states = rollouts["rollout_states"]  # (H+1, B, state_dim)
    # target_next_states = rollout_states[1:] + diff
    target_next_states = rollout_states[1:] + next_states_diff
    gt_states = torch.cat([rollout_states[0:1], target_next_states], dim=0)  # (H+1, B, state_dim)

    plt = _maybe_import_matplotlib()

    t = torch.arange(0, horizon + 1).cpu().numpy()
    for i in range(min(args.num_traj, rollout_states.shape[1])):
        pred_t = rollout_states[:, i, :].detach().cpu()
        gt_t = gt_states[:, i, :].detach().cpu()

        if args.unwrap_angle:
            shift = _align_2pi(float(pred_t[0, 0].item()), float(gt_t[0, 0].item()))
            pred_q = _unwrap_angle_series(pred_t[:, 0] + shift)
            gt_q = _unwrap_angle_series(gt_t[:, 0])
        else:
            pred_q = pred_t[:, 0]
            gt_q = gt_t[:, 0]

        pred = pred_t.numpy()
        gt = gt_t.numpy()

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(t, gt_q.numpy(), label="gt q", linewidth=2)
        axes[0].plot(t, pred_q.numpy(), label="pred q", linewidth=1)
        axes[0].set_ylabel("q (rad)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, gt[:, 1], label="gt qd", linewidth=2)
        axes[1].plot(t, pred[:, 1], label="pred qd", linewidth=1)
        axes[1].set_xlabel("timestep")
        axes[1].set_ylabel("qd (rad/s)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        fig.suptitle(f"SinglePendulum rollout {i} | horizon={horizon}")
        fig.tight_layout()
        fig.savefig(out_dir / f"rollout_{i:02d}.png", dpi=160)
        plt.close(fig)

    # Also save an error-per-step plot
    q_mse = error_stats["step-wise"]["q_error(MSE)"].detach().cpu().numpy()
    mse = error_stats["step-wise"]["error(MSE)"].detach().cpu().numpy()
    fig, ax = plt.subplots(1, 1, figsize=(10, 3.5))
    ax.plot(range(1, horizon + 1), mse, label="MSE", linewidth=2)
    ax.plot(range(1, horizon + 1), q_mse, label="q_MSE", linewidth=2)
    ax.set_xlabel("step")
    ax.set_ylabel("error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "error_per_step.png", dpi=160)
    plt.close(fig)

    print(f"Saved plots to: {out_dir}")
    print(
        f"Overall: mse={error_stats['overall']['error(MSE)'].item():.6f}, "
        f"q_mse={error_stats['overall']['q_error(MSE)'].item():.6f}"
    )


if __name__ == "__main__":
    main()
