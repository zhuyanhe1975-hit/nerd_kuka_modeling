# 🚀 快速启动指南

## 前置条件

```bash
# 1. 激活 conda 环境
conda activate nerd_py310

# 2. 进入项目目录
cd "/home/yhzhu/Industrial Robot/nerd_kuka_modeling"

# 3. 验证环境
python -c "import warp as wp; import torch; print(f'Warp: {wp.__version__}, PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## 方案 A: 使用现有模型（最快）

如果您想直接查看结果，使用已训练好的模型：

```bash
# 找到最新的 checkpoint
CHECKPOINT=$(find ./data/trained_models/SinglePendulum/demo -name "best_eval_model.pt" | sort | tail -1)
echo "Using checkpoint: $CHECKPOINT"

# 1. 轨迹验证（生成对比图）
python -m nrd_single_joint.visualize.validate_rollout \
    --checkpoint $CHECKPOINT \
    --num-traj 4

# 2. 实时对比查看器（GT vs NN）
python -m nrd_single_joint.visualize.viewer_gt_vs_nn \
    --checkpoint $CHECKPOINT \
    --steps 2000

# 3. 自由摆动测试
python -m nrd_single_joint.visualize.free_swing \
    --checkpoint $CHECKPOINT \
    --horizon 400

# 4. 查看训练曲线
tensorboard --logdir ./data/trained_models/SinglePendulum/demo
```

**预期结果**:
- 图表保存在 `./data/plots/SinglePendulum*/`
- TensorBoard 在 `http://localhost:6006`

---

## 方案 B: 从头开始（完整流程）

### 步骤 1: 生成数据集 (~2 分钟)

```bash
# 快速测试数据集（小）
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/my_demo.hdf5 \
    --num-envs 256 \
    --num-transitions 5000 \
    --trajectory-length 50 \
    --seed 42

# 或者完整数据集（大）
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/my_full.hdf5 \
    --num-envs 256 \
    --num-transitions 20000 \
    --trajectory-length 100 \
    --seed 42
```

**输出**: `./data/datasets/SinglePendulum/my_demo.hdf5`

### 步骤 2: 训练模型 (~5-10 分钟)

```bash
python -m nrd_single_joint.train.train \
    --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml \
    --cfg-overrides "algorithm.dataset.train_dataset_path ./data/datasets/SinglePendulum/my_demo.hdf5" \
    --logdir ./data/trained_models/SinglePendulum/my_run \
    --device cuda:0 \
    --print-style rsl \
    --print-every-iters 25 \
    --warp-quiet \
    --warp-hide-sim-deprecation
```

**输出**:
- Checkpoint: `./data/trained_models/SinglePendulum/my_run/*/nn/best_eval_model.pt`
- TensorBoard: `./data/trained_models/SinglePendulum/my_run/*/summaries/`

### 步骤 3: 验证模型

```bash
# 找到您的 checkpoint
MY_CHECKPOINT=$(find ./data/trained_models/SinglePendulum/my_run -name "best_eval_model.pt" | sort | tail -1)
echo "Using checkpoint: $MY_CHECKPOINT"
# 轨迹验证
python -m nrd_single_joint.visualize.validate_rollout \
    --checkpoint $MY_CHECKPOINT \
    --num-traj 4

# 实时查看器
python -m nrd_single_joint.visualize.viewer_gt_vs_nn \
    --checkpoint $MY_CHECKPOINT \
    --steps 2000
```

---

## 方案 C: 被动摆动数据集（无控制）

生成零力矩的自由摆动数据：

```bash
# 1. 生成被动数据集
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/my_passive.hdf5 \
    --num-envs 256 \
    --num-transitions 20000 \
    --trajectory-length 100 \
    --passive \
    --seed 42

# 2. 训练（修改配置文件中的数据集路径）
python -m nrd_single_joint.train.train \
    --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml \
    --cfg-overrides "algorithm.dataset.train_dataset_path ./data/datasets/SinglePendulum/my_passive.hdf5" \
    --logdir ./data/trained_models/SinglePendulum/my_passive_run \
    --device cuda:0

PASSIVE_CHECKPOINT=$(find ./data/trained_models/SinglePendulum/my_passive_run -name "best_eval_model.pt" | sort | tail -1)
echo "Using checkpoint: $PASSIVE_CHECKPOINT"

# 3. 查看被动摆动（不需要模型）
python -m nrd_single_joint.visualize.viewer_passive_pendulum --steps 2000


# 4. # 实时查看器
python -m nrd_single_joint.visualize.viewer_gt_vs_nn \
    --checkpoint $MY_CHECKPOINT \
    --steps 2000
---

## 常见问题

### Q1: 训练时 GPU 内存不足？
```bash
# 减小批次大小
--cfg-overrides "algorithm.batch_size 128"
```

### Q2: 想要更快的训练？
```bash
# 减少 epochs 和 iterations
--cfg-overrides "algorithm.num_epochs 2 algorithm.num_iters_per_epoch 200"
```

### Q3: 如何调整模型大小？
编辑 `nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml`:
```yaml
network:
  transformer:
    n_layer: 2      # 减少层数（默认 4）
    n_head: 2       # 减少注意力头（默认 4）
    n_embd: 64      # 减少嵌入维度（默认 128）
```

### Q4: 如何查看数据集内容？
```python
import h5py
with h5py.File('./data/datasets/SinglePendulum/demo.hdf5', 'r') as f:
    print(f['data'].keys())
    print(f'States shape: {f["data/states"].shape}')
    print(f'Total transitions: {f["data"].attrs["total_transitions"]}')
```

### Q5: 训练卡住不动？
```bash
# 检查 GPU 状态
nvidia-smi

# 使用 CPU（慢）
--device cpu
```

---

## 一键运行脚本

创建 `quick_run.sh`:

```bash
#!/bin/bash
set -e

echo "=== SinglePendulum Demo 快速运行 ==="

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerd_py310

# 进入项目目录
cd "/home/yhzhu/Industrial Robot/nerd_kuka_modeling"

# 1. 生成数据集
echo "[1/3] 生成数据集..."
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path ./data/datasets/SinglePendulum/quick_demo.hdf5 \
    --num-envs 256 \
    --num-transitions 5000 \
    --trajectory-length 50 \
    --seed 42

# 2. 训练模型
echo "[2/3] 训练模型..."
python -m nrd_single_joint.train.train \
    --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml \
    --cfg-overrides "algorithm.dataset.train_dataset_path ./data/datasets/SinglePendulum/quick_demo.hdf5 algorithm.num_epochs 2" \
    --logdir ./data/trained_models/SinglePendulum/quick_run \
    --device cuda:0 \
    --print-style rsl \
    --warp-quiet

# 3. 可视化
echo "[3/3] 可视化验证..."
CHECKPOINT=$(find ./data/trained_models/SinglePendulum/quick_run -name "best_eval_model.pt" | sort | tail -1)
python -m nrd_single_joint.visualize.validate_rollout \
    --checkpoint $CHECKPOINT \
    --num-traj 4

echo "=== 完成！查看结果: ./data/plots/SinglePendulum/ ==="
```

运行：
```bash
chmod +x quick_run.sh
./quick_run.sh
```

---

## 预期时间

| 步骤 | 时间 | 输出 |
|------|------|------|
| 数据生成（小） | ~1-2 分钟 | 251 KB HDF5 |
| 数据生成（大） | ~3-5 分钟 | 20 MB HDF5 |
| 训练（3 epochs） | ~5-10 分钟 | 3.2 MB checkpoint |
| 可视化 | ~30 秒 | PNG 图表 |
| **总计** | **~10-15 分钟** | 完整流程 |

---

## 下一步

1. **查看文档**: [nrd_single_joint/README.md](nrd_single_joint/README.md)
2. **项目总结**: [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
3. **任务清单**: [tasks.md](tasks.md)
4. **统计信息**: [PROJECT_STATS.md](PROJECT_STATS.md)

---

**提示**: 如果遇到问题，请检查：
- Conda 环境是否激活
- CUDA 是否可用 (`nvidia-smi`)
- 路径是否正确（注意空格需要引号）
- 数据集文件是否存在

**祝您使用愉快！** 🎉
