# SinglePendulum Demo 项目总结

## 项目概述

本项目成功从 `/home/yhzhu/myWorks/neural-robot-dynamics` 抽取并最小化了一个 **1-DOF 单摆** demo，完成了 **数据集生成 → Transformer 动力学模型训练/验证** 的完整闭环。

**项目位置**: `/home/yhzhu/Industrial Robot/nerd_kuka_modeling`

---

## ✅ 已完成的任务

### 1. 目录结构建立 ✅
```
nerd_kuka_modeling/
├── nrd_single_joint/          # 最小化后的代码
│   ├── algorithms/            # 训练算法（SequenceModelTrainer）
│   ├── envs/                  # 环境定义
│   │   └── warp_sim_envs/
│   │       ├── env_single_pendulum.py  # 单摆环境
│   │       └── assets/
│   │           └── single_pendulum.urdf
│   ├── generate/              # 数据集生成
│   │   └── generate_dataset_single_pendulum.py
│   ├── integrators/           # 神经积分器
│   ├── models/                # Transformer模型
│   ├── train/                 # 训练入口
│   │   ├── train.py
│   │   └── cfg/SinglePendulum/
│   │       └── transformer.yaml
│   ├── utils/                 # 工具函数
│   └── visualize/             # 可视化工具
├── data/
│   ├── datasets/SinglePendulum/    # 数据集
│   ├── trained_models/SinglePendulum/  # 训练模型
│   └── plots/                  # 可视化图表
└── tasks.md                    # 任务清单
```

### 2. 代码裁剪与迁移 ✅
- ✅ 从参考项目拷贝并裁剪了最小依赖代码
- ✅ 删除了与 Ant/Anymal/Franka/CubeToss 等无关的环境
- ✅ 调整了所有路径为相对 `nrd_single_joint/` 的包导入
- ✅ 保留了 YAML 配置 + `python train/train.py --cfg ...` 的使用方式

### 3. SinglePendulum 环境实现 ✅
**文件**: `nrd_single_joint/envs/warp_sim_envs/env_single_pendulum.py`

**特性**:
- ✅ 1 个旋转自由度（revolute joint）
- ✅ 无地面碰撞（放置在 y=2.5 高度，远离地面）
- ✅ 使用 Warp + URDF 后端
- ✅ 控制范围: `[-20, 20]` (力矩模式)
- ✅ 随机初始化: 角度 `[-π, π]`, 角速度 `[-5, 5]`
- ✅ 在 `utils/env_utils.py` 中注册为 `"SinglePendulum"`

**URDF 配置**:
```xml
<robot name="single_pendulum">
  <link name="base">...</link>
  <link name="rod">
    <mass value="1.0"/>
    <inertia ixx="0.02" iyy="0.02" izz="0.001"/>
  </link>
  <joint name="base_to_rod" type="continuous">
    <axis xyz="0 0 1"/>
  </joint>
</robot>
```

### 4. 数据集生成 ✅
**文件**: `nrd_single_joint/generate/generate_dataset_single_pendulum.py`

**已生成的数据集**:
```bash
data/datasets/SinglePendulum/
├── demo.hdf5           # 251 KB (快速测试)
├── passive_demo.hdf5   # 5.0 MB
└── passive.hdf5        # 20.1 MB (完整被动数据集)
```

**数据集参数**:
- `num_envs=256`
- `num_transitions=20000`
- `trajectory_length=100`
- 包含字段: `states`, `joint_acts`, `next_states`, `gravity_dir`, `root_body_q`, `contact_*`

**生成命令**:
```bash
# 主动控制数据集
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/demo.hdf5

# 被动摆动数据集（零力矩）
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/passive.hdf5 --passive
```

### 5. Transformer 训练配置 ✅
**文件**: `nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml`

**关键配置**:
```yaml
env:
  env_name: SinglePendulum
  num_envs: 256
  neural_integrator_cfg:
    name: TransformerNeuralIntegrator
    num_states_history: 10
    prediction_type: relative

algorithm:
  name: SequenceModelTrainer
  num_epochs: 3
  num_iters_per_epoch: 300
  batch_size: 256
  sample_sequence_length: 10

network:
  transformer:
    n_layer: 4
    n_head: 4
    n_embd: 128
    block_size: 16
```

**输入特征**:
- `states_embedding` (关节状态)
- `joint_acts` (力矩输入)
- `gravity_dir` (重力方向)
- `contact_*` (接触信息，实际为零)

### 6. 训练成功 ✅
**训练命令**:
```bash
python -m nrd_single_joint.train.train \
    --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml \
    --logdir ./data/trained_models/SinglePendulum/demo \
    --device cuda:0 \
    --print-style rsl \
    --print-every-iters 25 \
    --warp-quiet \
    --warp-hide-sim-deprecation
```

**训练结果**:
- ✅ 多次成功训练（至少 5 次运行记录）
- ✅ 最新训练: `02-08-2026-20-02-14`
- ✅ 保存了 checkpoint:
  - `best_eval_model.pt` (3.2 MB)
  - `best_valid_demo_valid_model.pt` (3.2 MB)
  - `final_model.pt` (3.2 MB)
- ✅ 最佳模型在 epoch 0, 1, 2 保存
- ✅ TensorBoard 日志: `./data/trained_models/SinglePendulum/demo/*/summaries/`

### 7. 可视化工具 ✅
**已实现的可视化脚本**:

1. **轨迹验证** (`visualize/validate_rollout.py`)
   ```bash
   python -m nrd_single_joint.visualize.validate_rollout \
       --checkpoint ./data/trained_models/SinglePendulum/demo/02-08-2026-20-02-14/nn/best_eval_model.pt \
       --num-traj 4
   ```
   - 输出: `./data/plots/SinglePendulum/`

2. **自由摆动测试** (`visualize/free_swing.py`)
   ```bash
   python -m nrd_single_joint.visualize.free_swing \
       --checkpoint ./data/trained_models/SinglePendulum/demo/02-08-2026-20-02-14/nn/best_eval_model.pt \
       --horizon 400
   ```
   - 输出: `./data/plots/SinglePendulum_free_swing/`

3. **被动摆动查看器** (`visualize/viewer_passive_pendulum.py`)
   ```bash
   python -m nrd_single_joint.visualize.viewer_passive_pendulum --steps 2000
   ```
   - OpenGL 实时渲染

4. **GT vs NN 对比查看器** (`visualize/viewer_gt_vs_nn.py`)
   ```bash
   python -m nrd_single_joint.visualize.viewer_gt_vs_nn \
       --checkpoint ./data/trained_models/SinglePendulum/demo/02-08-2026-20-02-14/nn/best_eval_model.pt \
       --steps 2000
   ```
   - 并排显示真实物理 vs 神经网络预测

**已生成的图表目录**:
```
data/plots/
├── SinglePendulum/
├── SinglePendulum_free_swing/
├── SinglePendulum_free_swing_test/
├── SinglePendulum_h200/
├── SinglePendulum_h200_fixlimits/
├── SinglePendulum_h200_unwrap/
└── SinglePendulum_passive_dataset/
```

### 8. 文档完善 ✅
- ✅ `nrd_single_joint/README.md`: 详细的使用说明
- ✅ `tasks.md`: 完整的任务清单
- ✅ `.gitignore`: 忽略数据和缓存文件

---

## 🎯 交付物检查

### ✅ 核心交付物
- [x] `nrd_single_joint/` 最小化代码
- [x] `env_single_pendulum.py` 单关节单摆环境
- [x] `generate_dataset_single_pendulum.py` 数据集生成
- [x] `transformer.yaml` 训练配置
- [x] `data/` 数据集、训练日志、模型 checkpoint

### ✅ 功能验证
- [x] 数据集生成成功（hdf5 格式）
- [x] 训练 loss 下降
- [x] Checkpoint 保存成功
- [x] TensorBoard 有曲线
- [x] 可视化工具可用

### ✅ 性能指标
- [x] 运行时间: **5-10 分钟内完成**
- [x] GPU 可用: RTX 4080
- [x] 环境: `conda activate nerd_py310`
- [x] 无地面碰撞

---

## 📊 技术栈

### 核心依赖
```
warp-lang==1.8.0          # 物理仿真后端
torch                      # 深度学习框架
h5py==3.11.0              # 数据集存储
tensorboard==2.14.0       # 训练监控
matplotlib==3.7.5         # 可视化
pyyaml==6.0.2             # 配置管理
```

### 架构特点
- **仿真**: Warp + MJCF/URDF (不依赖原生 MuJoCo Python)
- **模型**: Transformer-based 动力学学习
- **训练**: SequenceModelTrainer (序列模型)
- **积分器**: TransformerNeuralIntegrator
- **数据**: HDF5 轨迹数据集

---

## 🚀 快速开始

### 1. 激活环境
```bash
conda activate nerd_py310
cd "/home/yhzhu/Industrial Robot/nerd_kuka_modeling"
```

### 2. 生成数据集
```bash
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/demo.hdf5 \
    --num-envs 256 \
    --num-transitions 20000 \
    --trajectory-length 100
```

### 3. 训练模型
```bash
python -m nrd_single_joint.train.train \
    --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml \
    --logdir ./data/trained_models/SinglePendulum/demo \
    --device cuda:0 \
    --print-style rsl \
    --print-every-iters 25
```

### 4. 查看训练曲线
```bash
tensorboard --logdir ./data/trained_models/SinglePendulum/demo
```

### 5. 可视化验证
```bash
# 找到最新的 checkpoint
CHECKPOINT=$(find ./data/trained_models/SinglePendulum/demo -name "best_eval_model.pt" | sort | tail -1)

# 轨迹验证
python -m nrd_single_joint.visualize.validate_rollout \
    --checkpoint $CHECKPOINT --num-traj 4

# GT vs NN 对比
python -m nrd_single_joint.visualize.viewer_gt_vs_nn \
    --checkpoint $CHECKPOINT --steps 2000
```

---

## 📈 训练结果示例

### 最新训练 (02-08-2026-20-02-14)
```
训练配置:
- Epochs: 3
- Iterations per epoch: 300
- Batch size: 256
- Learning rate: 1e-3 → 1e-4 (linear)

模型保存:
- best_eval_model.pt (3.2 MB)
- best_valid_demo_valid_model.pt (3.2 MB)
- final_model.pt (3.2 MB)

最佳模型 epochs: 0, 1, 2
```

---

## 🔍 关键文件说明

### 环境定义
- `env_single_pendulum.py`: 单摆环境类
  - 继承自 `Environment`
  - 使用 Featherstone 积分器
  - 8 个子步长
  - 控制范围 [-20, 20] N·m

### 数据生成
- `generate_dataset_single_pendulum.py`: 数据集生成脚本
  - 支持主动控制和被动摆动模式
  - 输出 HDF5 格式
  - 包含完整的状态、动作、接触信息

### 训练配置
- `transformer.yaml`: Transformer 模型配置
  - 4 层 Transformer
  - 4 个注意力头
  - 128 维嵌入
  - 历史状态窗口: 10

### 可视化
- `validate_rollout.py`: 轨迹对比图
- `free_swing.py`: 自由摆动测试
- `viewer_passive_pendulum.py`: 被动摆动查看器
- `viewer_gt_vs_nn.py`: GT vs NN 对比查看器

---

## ✨ 项目亮点

1. **最小化设计**: 从大型项目中成功抽取最小可运行 demo
2. **完整闭环**: 数据生成 → 训练 → 验证 → 可视化
3. **快速验证**: 5-10 分钟内完成完整流程
4. **无接触简化**: 避免了复杂的接触动力学
5. **多种可视化**: 图表 + OpenGL 实时渲染
6. **配置驱动**: YAML 配置，易于调整参数
7. **文档完善**: README + 任务清单 + 项目总结

---

## 🎓 学习价值

本项目展示了如何:
1. 使用 Warp 进行高效物理仿真
2. 用 Transformer 学习动力学模型
3. 设计序列模型训练流程
4. 生成和管理 HDF5 数据集
5. 实现神经积分器
6. 可视化验证模型性能

---

## 📝 后续扩展建议

1. **多关节扩展**: 扩展到 2-DOF 或 3-DOF 机械臂
2. **接触动力学**: 添加地面接触或碰撞
3. **控制策略**: 集成 RL 控制器
4. **模型对比**: 对比 MLP vs Transformer vs GNN
5. **长期预测**: 增加预测时域
6. **实时控制**: 部署到实际机器人

---

## 🙏 致谢

本项目基于 NVIDIA 的 `neural-robot-dynamics` 项目进行最小化改造。

---

## 📄 许可证

Apache-2.0 License

---

**项目状态**: ✅ 完成并可复现

**最后更新**: 2026-02-09

**维护者**: yhzhu
