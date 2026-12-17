# FastRender-Wan22-MaskDISTS 单卡计时

本页实测数据记录于第二阶段 latent MSE 系数为 1 时。当前两套配置的第二阶段系数均为 0.2。

2026-12-17 在同一张空闲 NVIDIA A800-SXM4-80GB 上依次测试。每阶段实测 1 次优化器更新。采用 Wan2.2 TI2V 5B、BF16、单进程 FSDP、1344×768 分辨率和 158 个有效帧，补至 161 帧。与正式训练相同，每卡每次处理 1 条视频，梯度累积 2 次，解码块大小为 2。单卡全局批量 2，八卡为 16。

第一阶段抽到 4 和 6 张参考图。第二阶段加载上次第一阶段导出的权重，仅给首帧，对每条视频其余 157 张完整画面计算 DISTS。计时临时采用先前单样本校准的同等梯度目标，Decoder 与 DISTS 系数为 1.394549 和 0.090001。没有改动正式配置。

| 指标 | 第一阶段 | 第二阶段 |
| --- | ---: | ---: |
| 首次取数与准备（秒） | 24.56 | 26.98 |
| 第 1 条前向（秒） | 49.27 | 59.49 |
| 第 1 条反向（秒） | 83.51 | 84.38 |
| 第 1 条前后向合计（秒） | 132.81 | 143.88 |
| 第 2 条前向（秒） | 40.17 | 47.17 |
| 第 2 条反向（秒） | 90.82 | 89.19 |
| 第 2 条前后向合计（秒） | 130.99 | 136.36 |
| 梯度裁剪、统计、AdamW 与清梯度（秒） | 3.32 | 2.78 |
| 数据就绪至一次更新完成（秒） | 267.14 | 283.04 |
| 训练日志首步含首次取数（秒） | 291.70 | 310.02 |
| 训练区间 GPU 利用率采样均值（%） | 94.59 | 93.20 |
| 训练区间设备显存采样峰值（GiB） | 79.17 | 79.18 |
| PyTorch 活跃张量峰值（GiB） | 68.54 | 68.83 |
| 由第 2 条推算的两次前后向加一次更新（秒） | 265.31 | 275.51 |

## 计时边界

在前向、反向与优化器边界调用 CUDA 同步并测量墙钟时间。前向包括代理与参考编码、DiT、目标编码和视觉损失计算。第二阶段前向还包括分批计算 DISTS 对 RGB 的梯度。合计数包括检查和同步开销。两种单步计时都排除模型加载、一次性校准、验证及保存。

首次更新时 AdamW 创建状态，后续更新需要维护 EMA。由第 2 条推算的数值只反映该视频的速度。八卡每张卡仍执行两次前后向，可用数据就绪后的单步时间初估量级。实际速度还受 FSDP 分片、卡间通信、数据预取、最慢卡及缓存调整影响。本次未测试八卡或多步稳态均值。

## 复现步骤

使用 [benchmark_step.py](../scripts/benchmark_step.py)。先在项目根目录配置环境并把可见设备设为一张持续空闲的卡。以下命令使用单分片 00129。普通预检负责导出第二阶段计时需要的临时权重，随后各计时命令只执行一次更新，不保存模型。

```bash
export CUDA_VISIBLE_DEVICES=0
export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p logs
probe=$(mktemp -d logs/timing-XXXXXX)

NPROC_PER_NODE=1 bash scripts/train_maskdists.sh preflight stage1 \
  --refs 0 6 37 157 --save-probe "$probe/dit"

.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/benchmark_step.py stage1

.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/benchmark_step.py stage2 --config configs/train_maskdists_equal.json \
  --checkpoint "$probe/dit"
```

若已有第一阶段权重，可跳过预检并直接传入其目录。`--dry-run` 只检查分片、样本顺序、批量和参考系数。`--chunk 1` 可测试更小的解码块。复现上表使用默认块大小 2。

- `MEASURED.update_s` 从首个前向之前计算到优化器完成并检查显存。`step_time` 还计入首批数据准备。`hot_projection_s` 根据最后一条样本推算，不能替代连续多步测量。
- 此脚本只在测速进程中根据上次预检范数推导固定系数。常规训练使用 [8 条视频重新校准](training.md#梯度校准)。
- 上表的利用率和显存来自训练区间内的设备采样。可另开终端运行 `nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 2`，按实际卡号和 `BATCH_START` 至 `MEASURED` 时间段取值。
- 上次单卡实测使用的阶段一、二视频 ID 分别为 `scene20_player7_012250`、`scene20_player24_012250` 和 `scene20_player4_013750`、`scene20_player7_006750`。测速结果受设备、内存和分片读取速度影响。

[返回首页](../README.md) · [单样本预检与梯度](preflight.md)
