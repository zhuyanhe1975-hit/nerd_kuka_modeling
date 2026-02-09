# NERD KUKA Modeling - SinglePendulum Demo

基于 NVIDIA `neural-robot-dynamics` 的最小化 1-DOF 单摆 demo，实现了 **数据生成 → Transformer 训练 → 可视化验证** 的完整闭环。

---

## 📚 文档导航

> **💡 提示**: 查看 **[📑 项目文档索引](PROJECT_INDEX.md)** 获取完整的文档导航和使用指南

### 快速链接
- **[🚀 快速启动指南](QUICKSTART.md)** - 5 分钟上手，包含一键运行脚本
- **[📊 项目总结](PROJECT_SUMMARY.md)** - 完整的项目概述和技术细节
- **[📈 统计信息](PROJECT_STATS.md)** - 代码规模、数据规模、性能指标
- **[✅ 完成检查](PROJECT_CHECKLIST.md)** - 项目交付物和验证清单
- **[📝 任务清单](tasks.md)** - 详细的开发任务列表
- **[📖 代码文档](nrd_single_joint/README.md)** - 模块说明和 API 文档

---

## 🎯 项目特点

✅ **最小化设计** - 从大型项目中抽取最小可运行 demo
✅ **完整闭环** - 数据生成 → 训练 → 验证 → 可视化
✅ **快速验证** - 5-10 分钟完成完整流程
✅ **无接触简化** - 避免复杂的接触动力学
✅ **多种可视化** - 图表 + OpenGL 实时渲染
✅ **配置驱动** - YAML 配置，易于调整参数

---

## 🏗️ 项目结构

```
nerd_kuka_modeling/
├── nrd_single_joint/          # 核心代码（9,078 行）
│   ├── algorithms/            # 训练算法
│   ├── envs/                  # 环境定义
│   │   └── warp_sim_envs/
│   │       ├── env_single_pendulum.py  # 单摆环境
│   │       └── assets/single_pendulum.urdf
│   ├── generate/              # 数据集生成
│   ├── integrators/           # 神经积分器
│   ├── models/                # Transformer 模型
│   ├── train/                 # 训练入口
│   ├── utils/                 # 工具函数
│   └── visualize/             # 可视化工具
├── data/                      # 数据目录（130 MB）
│   ├── datasets/              # HDF5 数据集
│   ├── trained_models/        # 训练模型
│   └── plots/                 # 可视化图表
└── docs/                      # 文档（本文件等）
```

---

## ⚡ 快速开始

### 1. 环境准备

```bash
# 激活 conda 环境
conda activate nerd_py310

# 进入项目目录
cd "/home/yhzhu/Industrial Robot/nerd_kuka_modeling"
```

### 2. 使用现有模型（最快）

```bash
# 找到最新的 checkpoint
CHECKPOINT=$(find ./data/trained_models/SinglePendulum/demo -name "best_eval_model.pt" | sort | tail -1)

# 轨迹验证
python -m nrd_single_joint.visualize.validate_rollout --checkpoint $CHECKPOINT --num-traj 4

# 实时对比查看器（GT vs NN）
python -m nrd_single_joint.visualize.viewer_gt_vs_nn --checkpoint $CHECKPOINT --steps 2000
```

### 3. 从头训练（完整流程）

```bash
# 生成数据集
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/my_demo.hdf5

# 训练模型
python -m nrd_single_joint.train.train \
    --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml \
    --logdir ./data/trained_models/SinglePendulum/my_run \
    --device cuda:0

# 可视化验证
MY_CHECKPOINT=$(find ./data/trained_models/SinglePendulum/my_run -name "best_eval_model.pt" | tail -1)
python -m nrd_single_joint.visualize.validate_rollout --checkpoint $MY_CHECKPOINT --num-traj 4
```

**详细步骤请参考**: [QUICKSTART.md](QUICKSTART.md)

---

## 📊 技术栈

| 组件 | 技术 | 版本 |
|------|------|------|
| 物理仿真 | Warp | 1.8.0 |
| 深度学习 | PyTorch | CUDA |
| 数据存储 | HDF5 | 3.11.0 |
| 训练监控 | TensorBoard | 2.14.0 |
| 可视化 | Matplotlib | 3.7.5 |
| 配置管理 | PyYAML | 6.0.2 |

---

## 🎓 核心概念

### SinglePendulum 环境
- **自由度**: 1 个旋转关节
- **控制**: 力矩输入 [-20, 20] N·m
- **状态**: 角度 + 角速度
- **仿真**: Warp + URDF (Featherstone 积分器)

### Transformer 动力学模型
- **架构**: 4 层 Transformer (4 头, 128 维)
- **输入**: 历史状态序列 (10 步) + 动作 + 重力
- **输出**: 相对状态变化 (Δq, Δqd)
- **训练**: 序列模型训练器 (SequenceModelTrainer)

### 数据集
- **格式**: HDF5
- **内容**: 状态、动作、接触信息
- **规模**: 20,000 transitions (20 MB)
- **类型**: 主动控制 / 被动摆动

---

## 📈 训练结果

最新训练 (02-08-2026-20-02-14):
- ✅ 3 epochs, 300 iterations/epoch
- ✅ Batch size: 256
- ✅ Learning rate: 1e-3 → 1e-4 (linear)
- ✅ 模型大小: 3.2 MB (~800K 参数)
- ✅ 训练时间: ~5-10 分钟 (RTX 4080)

---

## 🔍 可视化工具

| 工具 | 功能 | 输出 |
|------|------|------|
| `validate_rollout.py` | 轨迹对比图 | PNG 图表 |
| `free_swing.py` | 自由摆动测试 | PNG 图表 |
| `viewer_passive_pendulum.py` | 被动摆动查看器 | OpenGL 实时渲染 |
| `viewer_gt_vs_nn.py` | GT vs NN 对比 | OpenGL 并排显示 |

---

## 📝 开发记录

### 已完成 ✅
- [x] 环境搭建和代码迁移
- [x] SinglePendulum 环境实现
- [x] 数据集生成工具
- [x] Transformer 训练配置
- [x] 模型训练和验证
- [x] 多种可视化工具
- [x] 完整文档编写

### 后续扩展建议
- [ ] 扩展到 2-DOF 或 3-DOF 机械臂
- [ ] 添加地面接触或碰撞
- [ ] 集成 RL 控制器
- [ ] 对比不同模型架构 (MLP vs Transformer vs GNN)
- [ ] 增加预测时域
- [ ] 部署到实际机器人

---

## 🛠️ 常见问题

### Q: GPU 内存不足？
```bash
--cfg-overrides "algorithm.batch_size 128"
```

### Q: 想要更快的训练？
```bash
--cfg-overrides "algorithm.num_epochs 2 algorithm.num_iters_per_epoch 200"
```

### Q: 如何查看数据集内容？
```python
import h5py
with h5py.File('./data/datasets/SinglePendulum/demo.hdf5', 'r') as f:
    print(f['data'].keys())
```

**更多问题**: 参考 [QUICKSTART.md](QUICKSTART.md)

---

## 🙏 致谢

本项目基于 NVIDIA 的 [neural-robot-dynamics](https://github.com/NVlabs/neural-robot-dynamics) 项目进行最小化改造。

---

## 📄 许可证

Apache-2.0 License

---

## 📧 联系方式

**维护者**: yhzhu
**最后更新**: 2026-02-09
**项目状态**: ✅ 完成并可复现

---

## 🔗 相关链接

- [NVIDIA Neural Robot Dynamics](https://github.com/NVlabs/neural-robot-dynamics)
- [Warp Documentation](https://nvidia.github.io/warp/)
- [PyTorch Documentation](https://pytorch.org/docs/)

---

**开始使用**: 查看 [QUICKSTART.md](QUICKSTART.md) 获取详细指南！ 🚀
