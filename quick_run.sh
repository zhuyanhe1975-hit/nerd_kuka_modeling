#!/bin/bash
set -e

# 解析模式参数
MODE="${1:-fast}"

case "$MODE" in
    fast|normal|precise)
        ;;
    *)
        echo "用法: $0 [fast|normal|precise]"
        echo ""
        echo "模式说明:"
        echo "  fast    - 快速验证 (~2分钟): 少量数据, 短训练, 适合测试流程"
        echo "  normal  - 标准训练 (~10分钟): 平衡速度和精度, 适合日常开发"
        echo "  precise - 精确训练 (~30分钟): 大数据集, 长训练, 适合最终评估"
        echo ""
        exit 1
        ;;
esac

echo "=== SinglePendulum Demo - $MODE 模式 ==="

# 根据模式设置参数
case "$MODE" in
    fast)
        NUM_ENVS=32
        NUM_TRANSITIONS=2000
        TRAJ_LENGTH=30
        NUM_EPOCHS=5
        BATCH_SIZE=128
        NUM_PLOT_TRAJ=2
        ;;
    normal)
        NUM_ENVS=64
        NUM_TRANSITIONS=5000
        TRAJ_LENGTH=50
        NUM_EPOCHS=10
        BATCH_SIZE=256
        NUM_PLOT_TRAJ=4
        ;;
    precise)
        NUM_ENVS=128
        NUM_TRANSITIONS=20000
        TRAJ_LENGTH=100
        NUM_EPOCHS=30
        BATCH_SIZE=512
        NUM_PLOT_TRAJ=8
        ;;
esac

echo "参数配置:"
echo "  - 环境数: $NUM_ENVS"
echo "  - 转换数: $NUM_TRANSITIONS"
echo "  - 轨迹长度: $TRAJ_LENGTH"
echo "  - 训练轮数: $NUM_EPOCHS"
echo "  - 批次大小: $BATCH_SIZE"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate nerd_py310

# 进入项目目录
cd "/home/yhzhu/Industrial Robot/nerd_kuka_modeling"

# 设置数据集和模型路径
DATASET_PATH="./data/datasets/SinglePendulum/quick_${MODE}.hdf5"
LOGDIR="./data/trained_models/SinglePendulum/quick_${MODE}"

# 1. 生成数据集
echo "[1/4] 生成数据集..."
python -m nrd_single_joint.generate.generate_dataset_single_pendulum \
    --dataset-path "$DATASET_PATH" \
    --num-envs $NUM_ENVS \
    --num-transitions $NUM_TRANSITIONS \
    --trajectory-length $TRAJ_LENGTH \
    --seed 42

# 2. 训练模型
echo "[2/4] 训练模型..."
python -m nrd_single_joint.train.train \
    --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml \
    --cfg-overrides "algorithm.dataset.train_dataset_path $DATASET_PATH algorithm.dataset.valid_datasets.demo_valid $DATASET_PATH algorithm.eval.dataset_path $DATASET_PATH algorithm.num_epochs $NUM_EPOCHS algorithm.batch_size $BATCH_SIZE" \
    --logdir "$LOGDIR" \
    --device cuda:0 \
    --print-style rsl \
    --warp-quiet

# 3. 可视化验证
echo "[3/4] 可视化验证..."
CHECKPOINT=$(find "$LOGDIR" -name "best_eval_model.pt" | sort | tail -1)

if [ -z "$CHECKPOINT" ]; then
    echo "错误: 未找到训练好的模型"
    exit 1
fi

echo "使用模型: $CHECKPOINT"

python -m nrd_single_joint.visualize.validate_rollout \
    --checkpoint "$CHECKPOINT" \
    --dataset "$DATASET_PATH" \
    --num-traj $NUM_PLOT_TRAJ

echo "✓ 图片已保存到: ./data/plots/SinglePendulum/"
ls -lh ./data/plots/SinglePendulum/*.png 2>/dev/null | tail -n $((NUM_PLOT_TRAJ + 1))

# 4. 交互式可视化
echo "[4/4] 启动交互式可视化..."
python -m nrd_single_joint.visualize.viewer_gt_vs_nn \
    --checkpoint "$CHECKPOINT"

echo ""
echo "=== 完成！==="
echo "模式: $MODE"
echo "数据集: $DATASET_PATH"
echo "模型: $LOGDIR"
echo "图片: ./data/plots/SinglePendulum/"
