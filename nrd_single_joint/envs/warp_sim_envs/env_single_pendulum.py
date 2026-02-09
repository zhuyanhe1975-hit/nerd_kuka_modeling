# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import warp as wp
import warp.sim

from nrd_single_joint.envs.warp_sim_envs.environment import Environment, IntegratorType


@wp.kernel(enable_backward=False)
def reset_init_state_single_pendulum(
    reset: wp.array(dtype=wp.bool),
    seed: int,
    random_reset: bool,
    dof_q_per_env: int,
    dof_qd_per_env: int,
    default_joint_q_init: wp.array(dtype=wp.float32),
    default_joint_qd_init: wp.array(dtype=wp.float32),
    # outputs
    joint_q: wp.array(dtype=wp.float32),
    joint_qd: wp.array(dtype=wp.float32),
):
    env_id = wp.tid()

    if reset:
        if not reset[env_id]:
            return

    if random_reset:
        state = wp.rand_init(seed, env_id)
        joint_q[env_id * dof_q_per_env + 0] = wp.randf(state, -wp.pi, wp.pi)
        joint_qd[env_id * dof_qd_per_env + 0] = wp.randf(state, -5.0, 5.0)
    else:
        for i in range(dof_q_per_env):
            joint_q[env_id * dof_q_per_env + i] = default_joint_q_init[i]
        for i in range(dof_qd_per_env):
            joint_qd[env_id * dof_qd_per_env + i] = default_joint_qd_init[i]


class SinglePendulumEnvironment(Environment):
    robot_name = "SinglePendulum"
    sim_name = "env_single_pendulum"
    env_offset = (2.0, 0.0, 2.0)

    sim_substeps_featherstone = 8
    integrator_type = IntegratorType.FEATHERSTONE

    # keep a ground plane but place the pendulum high above it so it never collides
    activate_ground_plane = True
    num_rigid_contacts_per_env = 0

    controllable_dofs = [0]
    control_gains = [1.0]
    # Treat actions as torque directly (keeps dataset/eval consistent with joint_acts).
    control_limits = [(-20.0, 20.0)]

    def __init__(self, seed=42, random_reset=True, **kwargs):
        self.seed = seed
        self.random_reset = random_reset
        super().__init__(**kwargs)

    def create_articulation(self, builder: wp.sim.ModelBuilder):
        urdf_path = os.path.join(os.path.dirname(__file__), "assets", "single_pendulum.urdf")
        wp.sim.parse_urdf(
            urdf_path,
            builder,
            xform=wp.transform((0.0, 2.5, 0.0), wp.quat_identity()),
            floating=False,
            armature=0.01,
            stiffness=0.0,
            damping=0.0,
            limit_ke=1.0e4,
            limit_kd=1.0e1,
            enable_self_collisions=False,
            collapse_fixed_joints=True,
        )
        builder.joint_q[-1:] = [0.0]
        builder.joint_qd[-1:] = [0.0]

        for i in range(builder.joint_axis_count):
            builder.joint_act[i] = 0.0
            builder.joint_axis_mode[i] = wp.sim.JOINT_MODE_FORCE

    def reset_envs(self, env_ids: wp.array = None):
        wp.launch(
            reset_init_state_single_pendulum,
            dim=self.num_envs,
            inputs=[
                env_ids,
                self.seed,
                self.random_reset,
                self.dof_q_per_env,
                self.dof_qd_per_env,
                self.model.joint_q,
                self.model.joint_qd,
            ],
            outputs=[
                self.state.joint_q,
                self.state.joint_qd,
            ],
            device=self.device,
        )
        self.seed += self.num_envs
