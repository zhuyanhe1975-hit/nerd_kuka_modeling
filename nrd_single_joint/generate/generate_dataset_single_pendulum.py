"""
Generate a small trajectory-mode dataset for SinglePendulum (contact-free in practice).
"""

import argparse
import os

import h5py

from nrd_single_joint.envs.neural_environment import NeuralEnvironment
from nrd_single_joint.generate.trajectory_sampler import TrajectorySampler
from nrd_single_joint.utils.commons import (
    JOINT_ACT_SCALE,
    JOINT_Q_MAX,
    JOINT_Q_MIN,
    JOINT_QD_MAX,
    JOINT_QD_MIN,
)
from nrd_single_joint.utils.python_utils import set_random_seed


def collect_dataset(
    num_envs: int,
    num_transitions: int,
    trajectory_length: int,
    dataset_path: str,
    passive: bool = False,
    seed: int = 0,
    render: bool = False,
):
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)

    data_writer = h5py.File(dataset_path, "w")
    data_grp = data_writer.create_group("data")
    data_grp.attrs["env"] = "SinglePendulum"
    data_grp.attrs["mode"] = "trajectory"

    env = NeuralEnvironment(
        env_name="SinglePendulum",
        num_envs=num_envs,
        neural_integrator_cfg={},
        neural_model=None,
        default_env_mode="ground-truth",
        warp_env_cfg={"seed": seed},
        render=render,
        device="cuda:0",
    )

    robot_name = env.robot_name
    sampler = TrajectorySampler(
        env,
        joint_q_min=JOINT_Q_MIN[robot_name],
        joint_q_max=JOINT_Q_MAX[robot_name],
        joint_qd_min=JOINT_QD_MIN[robot_name],
        joint_qd_max=JOINT_QD_MAX[robot_name],
        joint_act_scale=JOINT_ACT_SCALE[robot_name],
        contact_prob=0.0,
    )

    rollouts = sampler.sample_trajectories_joint_act_mode(
        num_transitions=num_transitions,
        trajectory_length=trajectory_length,
        passive=passive,
        initial_states_source="sample",
        render=render,
    )

    data_grp.attrs["total_trajectories"] = rollouts["states"].shape[1]
    data_grp.attrs["total_transitions"] = (
        rollouts["states"].shape[0] * rollouts["states"].shape[1]
    )

    data_grp.create_dataset("gravity_dir", data=rollouts["gravity_dir"].detach().cpu().numpy())
    data_grp.create_dataset("root_body_q", data=rollouts["root_body_q"].detach().cpu().numpy())
    data_grp.create_dataset("states", data=rollouts["states"].detach().cpu().numpy())
    data_grp.create_dataset(
        "contact_normals", data=rollouts["contacts"]["contact_normals"].detach().cpu().numpy()
    )
    data_grp.create_dataset(
        "contact_depths", data=rollouts["contacts"]["contact_depths"].detach().cpu().numpy()
    )
    data_grp.create_dataset(
        "contact_points_0", data=rollouts["contacts"]["contact_points_0"].detach().cpu().numpy()
    )
    data_grp.create_dataset(
        "contact_points_1", data=rollouts["contacts"]["contact_points_1"].detach().cpu().numpy()
    )
    data_grp.create_dataset(
        "contact_thicknesses",
        data=rollouts["contacts"]["contact_thicknesses"].detach().cpu().numpy(),
    )
    data_grp.create_dataset("joint_acts", data=rollouts["joint_acts"].detach().cpu().numpy())
    data_grp.create_dataset("next_states", data=rollouts["next_states"].detach().cpu().numpy())

    data_grp.attrs["state_dim"] = rollouts["states"].shape[-1]
    data_grp.attrs["contact_prob"] = 0.0
    data_grp.attrs["num_contacts_per_env"] = rollouts["contacts"]["contact_depths"].shape[-1]
    data_grp.attrs["joint_act_dim"] = rollouts["joint_acts"].shape[-1]
    data_grp.attrs["next_state_dim"] = rollouts["next_states"].shape[-1]

    data_writer.flush()
    data_writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=str, default="./data/datasets/SinglePendulum/demo.hdf5")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-transitions", type=int, default=20000)
    parser.add_argument("--trajectory-length", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--passive",
        action="store_true",
        help="Generate a passive dataset (zero torque, free swing under gravity).",
    )
    args = parser.parse_args()

    set_random_seed(args.seed)
    collect_dataset(
        num_envs=args.num_envs,
        num_transitions=args.num_transitions,
        trajectory_length=args.trajectory_length,
        dataset_path=args.dataset_path,
        passive=args.passive,
        seed=args.seed,
        render=args.render,
    )


if __name__ == "__main__":
    main()
