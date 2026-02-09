# SinglePendulum demo

## 0) Env
- `conda activate nerd_py310`

## 1) Generate a small dataset
- `python -m nrd_single_joint.generate.generate_dataset_single_pendulum --dataset-path ./data/datasets/SinglePendulum/demo.hdf5`
  - 说明：本 demo 中 `action`/`joint_act` 都按“力矩（torque）”理解，范围约 `[-20, 20]`。
  - 生成“零力矩自由摆”数据集：`--passive`（例如 `./data/datasets/SinglePendulum/passive.hdf5`）

## 2) Train (Transformer system ID)
- `python -m nrd_single_joint.train.train --cfg nrd_single_joint/train/cfg/SinglePendulum/transformer.yaml --logdir ./data/trained_models/SinglePendulum/demo --device cuda:0`
- rsl-rl 风格输出（默认开启）：`--print-style rsl --print-every-iters 25`
- 默认已静默 Warp 的 banner/module load 日志：`--warp-quiet --warp-hide-sim-deprecation`
- 如果你坚持用 `conda run`，建议加 `--no-capture-output` 才能实时看到输出：  
  `conda run --no-capture-output -n nerd_py310 python -u -m nrd_single_joint.train.train ...`

## 3) TensorBoard
- `tensorboard --logdir ./data/trained_models/SinglePendulum/demo`

## 4) Visual validation (plots)
- `python -m nrd_single_joint.visualize.validate_rollout --checkpoint ./data/trained_models/SinglePendulum/demo/nn/best_eval_model.pt --num-traj 4`
- 输出目录默认：`./data/plots/SinglePendulum/`
- 如果你训练时没加 `--no-time-stamp`，实际 checkpoint 会在时间戳子目录下；可以先找路径：  
  `find ./data/trained_models -name best_eval_model.pt | sort`

## 5) Free swing (zero torque) plot
- `python -m nrd_single_joint.visualize.free_swing --checkpoint ./data/trained_models/SinglePendulum/demo/nn/best_eval_model.pt --horizon 400`

## 6) Passive viewer (OpenGL)
- `python -m nrd_single_joint.visualize.viewer_passive_pendulum --steps 2000`

## 7) GT vs NN viewer (OpenGL, side-by-side)
- `python -m nrd_single_joint.visualize.viewer_gt_vs_nn --checkpoint ./data/trained_models/SinglePendulum/demo/nn/best_eval_model.pt --steps 2000`
