# 单关节最小 Demo（Warp+MJCF，Transformer 动力学学习）任务清单

## 目标与约束
- **目标**：从 `/home/yhzhu/myWorks/neural-robot-dynamics` 抽取并最小化一个 **1-DOF 单摆** demo（类似 pendulum），完成 **数据集生成 → Transformer 动力学模型训练/验证** 的闭环。
- **仿真后端**：Warp + MJCF/URDF（不要求原生 `mujoco` Python 引擎）。
- **无地面碰撞**：不启用 ground plane / 不配置接触体，或将摆放在远离地面区域。
- **运行环境**：`conda` 环境 `nerd_py310`；GPU `RTX 4080`；快速跑通规模（**5–10 分钟**）。
- **交付位置**：本仓库 `/home/yhzhu/Industrial Robot/nerd_kuka_modeling` 内独立可跑。
- **数据与日志**：统一放到本仓库 `./data/`。
- **入口方式**：保留 **YAML 配置 + `python train/train.py --cfg ...`** 的使用方式。

## 交付物（建议结构）
- `nrd_single_joint/`：最小化后的代码（从 neural-robot-dynamics vendor/裁剪而来）
- `nrd_single_joint/envs/warp_sim_envs/env_single_pendulum.py`：单关节单摆环境（无接触）
- `nrd_single_joint/generate/generate_dataset_single_pendulum.py`：生成小数据集（hdf5）
- `nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml`：训练配置（Transformer）
- `data/`：数据集、训练日志、模型 checkpoint

## Tasks
- [ ] 1. 建立本仓库目录骨架：`nrd_single_joint/{algorithms,envs,generate,integrators,models,train,utils}` 与 `data/{datasets,trained_models}`
- [ ] 2. 从 `/home/yhzhu/myWorks/neural-robot-dynamics` **拷贝并裁剪**最小依赖代码（以能跑通数据生成+训练为准）
  - [ ] 2.1 先全量拷贝候选子模块到 `nrd_single_joint/`，再按 import 依赖裁剪（推荐顺序：`envs/`→`integrators/`→`models/`→`utils/`→`algorithms/`→`train/`→`generate/`）
  - [ ] 2.2 删除与 Ant/Anymal/Franka/CubeToss 等无关的 env、sampler、cfg、pretrained_models
  - [ ] 2.3 将所有路径相关的 `base_dir/sys.path.append(...)` 调整为相对 `nrd_single_joint/` 可用（或改为包导入）
- [ ] 3. 实现 **SinglePendulum** 环境（1 revolute DOF、无地面/无接触）
  - [ ] 3.1 新增 `envs/warp_sim_envs/env_single_pendulum.py`：用 `wp.sim.ModelBuilder` 创建 1 链条（1 body + 1 revolute joint），`activate_ground_plane=False`
  - [ ] 3.2 设定 `controllable_dofs=[0]`、`control_limits=[(-1,1)]`（或更小范围），提供 reset 随机初始角度/角速度
  - [ ] 3.3 在 `utils/env_utils.py` 的 `ENV_CLS` 注册 `env_name: "SinglePendulum"`
- [ ] 4. 打通 **小数据集生成**（无接触，hdf5）
  - [ ] 4.1 新增 `generate/generate_dataset_single_pendulum.py`：参考 `generate/generate_dataset_contact_free.py`
  - [ ] 4.2 数据输出到 `./data/datasets/SinglePendulum/`，规模建议（快速跑通）：`num_envs=256`，`num_transitions=20000`，`trajectory_length=100`
  - [ ] 4.3 确认写入字段满足训练读取：`states/joint_acts/next_states/gravity_dir/root_body_q`（contact 字段可写零张量或在训练侧禁用）
- [ ] 5. 配置 Transformer 训练（SequenceModelTrainer）
  - [ ] 5.1 新增 `train/cfg/SinglePendulum/transformer.yaml`（参考 `train/cfg/Pendulum/transformer.yaml`）
  - [ ] 5.2 将 `dataset.train_dataset_path / valid_datasets / eval.dataset_path` 指向 `./data/datasets/SinglePendulum/...hdf5`
  - [ ] 5.3 输入项最小化：优先只保留 `states_embedding`, `joint_acts`, `gravity_dir`（如框架强制需要 contact 字段，则保持但数据为 0）
  - [ ] 5.4 快速跑通参数：`num_epochs=2~5`、`num_iters_per_epoch=200~500`、`batch_size=256`、`num_states_history=10`
- [ ] 6. 写一套最小运行说明（README 级别，放在本仓库或 demo 目录）
  - [ ] 6.1 环境激活：`conda activate nerd_py310`
  - [ ] 6.2 生成数据：`python -m nrd_single_joint.generate.generate_dataset_single_pendulum ...`
  - [ ] 6.3 训练：`python -m nrd_single_joint.train.train --cfg ... --logdir ./data/trained_models/SinglePendulum/demo --device cuda:0`
  - [ ] 6.4 TensorBoard：`tensorboard --logdir ./data/trained_models/SinglePendulum/demo`
- [ ] 7. 快速自检（5–10 分钟内完成）
  - [ ] 7.1 确认 GPU 可用（Warp CUDA + torch CUDA）
  - [ ] 7.2 数据集能被 `BatchTransitionDataset` 正常读取、shape 正确
  - [ ] 7.3 训练 loss 能下降（至少趋势下降），并能保存 checkpoint

## Done 定义
- 单命令链路可复现：**生成小数据集 → 跑 2–5 个 epoch → TensorBoard 有曲线 → checkpoint 保存成功**。

