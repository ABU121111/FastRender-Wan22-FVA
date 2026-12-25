# FastRender Wan2.2 · Hidden-state FVA

默认训练使用 [train_fva.json](configs/train_fva.json)。两个阶段都只用每段首帧和完整白模做单步渲染，从第 1 步开始对齐第 **8、16、24** 个 DiT block 输出的 hidden state。训练目标和验证数据流见 [FVA 实现说明](docs/fva.md)。

| 配置 | Stage 1 | Stage 2 |
| --- | --- | --- |
| 训练数据 | 9,600 条各切 5 段，每段用自己的首帧 | 其余 20,997 条整片 |
| 有效帧 → 补齐 | 31 或 32 → 33 | 158 → 161 |
| 轮数和更新数 | 1 轮，共 3,000 步 | 2 轮，共 2,626 步 |
| 学习率 | 前 50 步预热至 2e-5 | 1e-5 |
| 损失 | Latent MSE、RGB L1、Decoder、DISTS、FVA | 同左 |

每阶段开始时，使用 8 条样本校准损失系数。FVA 相对 RGB L1 的目标梯度范数比例为 **0.2**，在 DiT 输入投影的后续帧特征上测量。实际系数见各阶段的 `fva_calibration.json`，阶段内保持不变。Decoder 与 DISTS 仍在预测 latent 上校准。

### 正式训练

在原来的 `bmt/code` 下克隆本仓库，与 `FastRender-pcflow2` 并列。启动脚本自动将仓库上两级目录识别为 `BM_ROOT`。如果仓库放在其他位置，可设置 `export BM_ROOT=/path/to/bmt`。

启动脚本沿用 MaskDISTS 的 Inspire 环境和模型目录。默认使用 `$BM_ROOT/code/FastRender-pcflow2/.venv/bin/python`、`$BM_ROOT/data/FastRender` 及 `$BM_ROOT/model` 下的 `Wan2.2-TI2V-5B/`、`vgg16.pth` 和 `dists.pt`。已有权重时只运行训练命令即可。启动训练不会下载权重。

两个阶段的在线分支和 EMA 分支都固定首帧时间步为 0，后续时间步为 660。每条样本的混合比例 r 只影响 EMA 输入。

```bash
# 在 bmt/code 下首次使用
git clone https://github.com/ABU121111/FastRender-Wan22-FVA.git
cd FastRender-Wan22-FVA
# 仅在缺少 VGG16 或 DISTS 权重时运行 bash scripts/download_models.sh
bash scripts/launch_training.sh
```

默认 8 卡，全局批量 16。训练按顺序运行两个阶段，自动从各自最新检查点恢复。单独启动可在命令后加 `stage1` 或 `stage2`。默认输出在 `output/FVA`，与旧版分开。可设置 `BM_ROOT`、`PYTHON`、`MODEL_ROOT`、`WAN_MODEL_DIR`、`DATASET_DIR`、`OUTPUT_ROOT` 和 `NPROC_PER_NODE`。使用项目相对路径时可直接通过 `bash scripts/train_maskdists.sh train stage1` 与 `bash scripts/train_maskdists.sh train stage2` 启动，脚本名沿用旧版。

FVA 的 `memory_limit_gib` 默认为 `"auto"`，训练和推理按每张卡的 CUDA 可见总显存设置上限，额外预留 0 GiB。VAE 编解码块大小和 DISTS 微批均恢复为 2，启用解码缓存预取，GPU 缓存从 2 组起步，最多 6 组。上限随设备容量变化，分辨率和批量保持原配置，显存不足仍可能 OOM。下方旧版测速数据只适用于旧掩码模型。

### 单步推理

```bash
.venv/bin/python train_large.py render --checkpoint output/FVA/stage2/last \
  --proxy input/proxy.mp4 --reference input/first.png --output output/render.mp4
```

默认选择 EMA 权重。推理不创建投影头，只运行一次 DiT，不接受额外 RGB 帧。

<details>
<summary>旧掩码版说明、历史测速和显式配置启动方式</summary>

## 旧版 FastRender-Wan22-MaskDISTS

将一段白模代理视频和一个或多个已知 RGB 帧转换为完整渲染视频。基础模型为 **Wan2.2-TI2V-5B**。两个阶段都训练 1344×768、24 FPS、158 帧的整段视频。固定从代理起点 `p = 0` 出发，一次 DiT 前向完成预测。训练不依赖 DINO 或文本编码器。

[训练方法与公式](docs/training.md) · [环境、权重和数据](docs/data.md) · [单步验证](docs/preflight.md) · [单卡速度与复现方法](docs/timing.md) · [默认配置](configs/train_maskdists.json) · [等强配置](configs/train_maskdists_equal.json)

## 训练计划

| 项目 | 第一阶段 `stage1` | 第二阶段 `stage2` |
| --- | --- | --- |
| 独立视频 | 9,600 | 其余 20,997 |
| 数据遍历 | 2 轮，每轮重新打乱 | 2 轮，每轮重新打乱 |
| 已知 RGB | 1 至 6 帧，含首帧，同一视频两轮数量不同 | 仅首帧 |
| 损失 | 掩码 latent MSE + RGB L1 | 0.2 × 掩码 latent MSE + RGB L1 + 加权 Decoder 和 DISTS |
| 训练参数 | DiT 和参考帧投影 | DiT，冻结额外参考帧投影 |
| 学习率 | 前 50 步线性升到 2e-5，之后固定 | 固定 1e-5 |
| 每卡批量 × 梯度累积 | 1 × 2 | 1 × 2 |
| 8 卡全局批量 | 16 | 16，轮末最后一批含 5 个有效样本 |
| 优化器更新数 | 1,200 | 2,626 |

给定帧和补帧不参与直接像素监督。第一阶段会跳过包含已知帧的混合 latent 时间组，组内未知 RGB 仍参与 L1。第二阶段用全部 157 张未知帧计算完整 DISTS，每批处理 2 张整图。推理在导出前将参考 RGB 原样写回对应位置。

## 从现有环境启动

### Inspire 一键下载和训练

已按现有 BMT 目录配置。默认复用 `bmt/code/FastRender-pcflow2/.venv/bin/python`、`bmt/model/Wan2.2-TI2V-5B` 和 `bmt/data/FastRender`。依赖清单与 CRD 仓库相同。

在本仓库根目录执行以下命令。下载脚本将两个视觉权重写入 `bmt/model/vgg16.pth` 和 `bmt/model/dists.pt`，优先使用 `hf-mirror.com`，失败后尝试官方源，支持断点续传和 SHA-256 校验。VGG 镜像采用 timm 发布的原始 torchvision 参数，文件封装与官方 `.pth` 不同，加载时提取相同的 `features.*` 张量。

```bash
bash scripts/download_models.sh
CONFIG=configs/train_maskdists.json bash scripts/launch_training.sh
```

启动脚本直接使用已有虚拟环境，依次运行 `stage1` 和 `stage2`，自动从各阶段最新检查点恢复。默认 8 卡、全局批量 16、每卡批量 1、梯度累积 2，分别训练 1,200 和 2,626 步。两套 JSON 配置及启动脚本生成的运行配置均设为 `memory_limit_gib=79.2`。下载与训练分别执行。

每阶段仅保留最新检查点，默认输出到 `output/MaskDISTS/stage1` 和 `output/MaskDISTS/stage2`，验证视频按步骤全部保留。仅启动指定阶段可用 `bash scripts/launch_training.sh stage1` 或 `bash scripts/launch_training.sh stage2`。第二阶段需要本项目第一阶段的检查点。

可用 `BM_ROOT` 覆盖 BMT 根目录，`PYTHON`、`MODEL_ROOT`、`WAN_MODEL_DIR`、`DATASET_DIR`、`OUTPUT_ROOT` 和 `NPROC_PER_NODE` 可分别覆盖默认路径或卡数。下载脚本也支持 `--output /path/to/model`，训练时相应设置 `MODEL_ROOT`。等强配置使用 `CONFIG=configs/train_maskdists_equal.json bash scripts/launch_training.sh`，第二阶段输出到 `stage2_equal`。

### 上游启动方式

```bash
git clone git@github.com:ShanwenTan/FastRender-Wan22-MaskDISTS.git
cd FastRender-Wan22-MaskDISTS
```

沿用[上游项目](https://github.com/ShanwenTan/FastRender-Wan22-DINO-MSE/tree/5959f006ec53c97031e1f687f3d3c6573a5a047e)的相对路径。在根目录准备 `.venv`、`models/Wan2.2-TI2V-5B`、`data/FastRender/train/magpie` 和 `data/FastRender/validation`。第二阶段还需要 `models/vgg16.pth` 与 `models/dists.pt`。已有的环境、权重与数据目录可以用软链接复用。新环境请先看[安装与数据检查](docs/data.md)。

### 默认八卡训练

```bash
export CONFIG=configs/train_maskdists.json
bash scripts/train_maskdists.sh train stage1 &&
bash scripts/train_maskdists.sh train stage2
```

启动器使用本机 8 个进程。`PYTHON` 可指定 Python 解释器，`CONFIG` 可指定 JSON 配置，`NPROC_PER_NODE` 可覆盖默认进程数。更换卡数时需核对全局批量、累积次数和校准样本数。两阶段顺序执行，第二阶段加载 `output/MaskDISTS/stage1/last` 的在线 DiT 权重，并初始化自己的优化器。

### 第二阶段的两套梯度目标

以下三个数依次表示 **RGB L1、Decoder、DISTS 对预测 latent 的目标梯度范数比例**。两个视觉项的实际损失系数由 8 条视频校准得到，随后固定。两套配置的 latent MSE 系数均为第一阶段 1、第二阶段 **0.2**（`curriculum.stage2.latent_weight`）。RGB L1 系数保持 1。第二阶段日志中的 `latent_loss` 是原始 MSE，`latent_weighted` 是计入总损失的加权值。

| 选择 | 梯度目标 | 输出目录 |
| --- | --- | --- |
| [默认训练](configs/train_maskdists.json) | 1 ∶ 0.30 ∶ 0.50 | `output/MaskDISTS/stage2` |
| [等强实验](configs/train_maskdists_equal.json) | 1 ∶ 1 ∶ 1 | `output/MaskDISTS/stage2_equal` |

若希望复现最新测速采用的等强目标，沿用同一个第一阶段，从以下命令启动第二阶段。两个第二阶段的输出各自独立。

```bash
CONFIG=configs/train_maskdists_equal.json bash scripts/train_maskdists.sh train stage2
```

单卡计时使用事先计算的系数。正式训练会重新校准。实际系数可大于 1，校准样本的梯度范数及相对比例保存在该阶段的 `visual_weights.json`。详见[校准方法](docs/training.md#梯度校准)。

## 恢复、验证与记录

在需要恢复的阶段运行对应命令。保持初始配置、进程数和输出目录一致。已有的第一阶段检查点可继续使用。若第二阶段已经按旧权重 1 训练，原进程不会自动切换。使用新权重时，从第一阶段 `last` 在空闲的新输出目录启动第二阶段。

```bash
export CONFIG=configs/train_maskdists.json
bash scripts/train_maskdists.sh train stage1 --resume
bash scripts/train_maskdists.sh train stage2 --resume
CONFIG=configs/train_maskdists_equal.json bash scripts/train_maskdists.sh train stage2 --resume
```

- 每 100 步以及阶段末尾保存一次，`last` 指向最近检查点。保存成功后旧检查点会删除。需要长期保留某一步时，请在下次保存前单独归档。
- 检查点包含在线 DiT、EMA、每个进程的优化器状态及随机数状态。`training_config.json` 记录解析后的配置，`metrics/*.jsonl` 记录每步损失、梯度范数、显存和速度。控制台每 10 步打印一次。
- 使用 EMA 在 5 条固定长视频上验证，结果保存在 `validation/step-XXXXXX/`，包括预览视频和 `cases.json`。如果验证 PNG 尺寸与原视频不一致，仅读取对应 `render.mp4` 的第 0 帧作为条件，实际参考来源写入验证记录。
- 默认关闭 W&B 和训练时自动下载。模型文件、数据、日志、检查点、Python 环境和密钥不随仓库分发。

### 训练中的分项梯度比

默认在正式训练的第 1 步、每 100 步（跟随 `save_every`）和最后一步，取主卡首条有效训练样本。控制台与当前阶段 `metrics/*.jsonl` 同步记录以下字段。

| 字段 | 相对 RGB L1 的加权梯度范数 | 阶段 |
| --- | --- | --- |
| `grad_ratio_latent` | 加权 latent MSE（第一阶段 1，第二阶段 0.2） | 两阶段 |
| `grad_ratio_rgb_l1` | RGB L1，自身为 1 | 两阶段 |
| `grad_ratio_decoder` | Decoder bottleneck MSE | 第二阶段 |
| `grad_ratio_dists` | 完整 DISTS | 第二阶段 |

取值位置是预测 latent，排除固定的首帧。单条样本的实际比值会随训练波动。记录器在参数更新后用本步预测副本单独计算，不更新权重。采样步会额外执行冻结 VAE 等计算。未采样的行省略这些字段。可用 `GRAD_RATIO_EVERY=200` 调低采样频率，`GRAD_RATIO_EVERY=0` 关闭，均无需更改训练配置或检查点。参见[测量方法与开销](docs/training.md#训练中的分项梯度比)。

## 单卡预检与性能

仅需 `magpie-00129.tar`。先选择一张空闲卡。以下两个命令各完成一次参数更新，用临时目录验证阶段间的权重交接。预检不写正式训练目录。

```bash
(
  export CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1
  mkdir -p logs
  probe_dir=$(mktemp -d logs/probe-XXXXXX)
  export CONFIG=configs/train_maskdists.json
  bash scripts/train_maskdists.sh preflight stage1 --refs 0 6 37 157 --save-probe "$probe_dir/dit" &&
  bash scripts/train_maskdists.sh preflight stage2 --load-probe "$probe_dir/dit"
)
```

普通预检每卡用 1 条视频，单卡默认解码块大小为 1。若需测量正式八卡每张卡的工作量，请使用[单卡计时脚本](docs/timing.md)。该脚本累积 2 条视频，解码块大小为 2。

| 单张 A800 80GB，两个阶段各实测一步 | 第一阶段 | 第二阶段等强实验 |
| --- | ---: | ---: |
| 数据就绪至参数更新结束 | 267.14 秒 | 283.04 秒 |
| 含首次取数 | 291.70 秒 | 310.02 秒 |
| 训练区间 GPU 利用率采样均值 | 94.59% | 93.20% |
| 设备显存采样峰值 | 79.17 GiB | 79.18 GiB |
| PyTorch 活跃张量峰值 | 68.54 GiB | 68.83 GiB |

单卡测试已完成前向、反向、梯度裁剪、优化器更新和阶段交接。八卡通信、多步稳态吞吐、完整收敛和最终画质仍需在全量环境验证。

## 推理

输入代理需满足原始分辨率、FPS 与帧数约束。`--reference` 为首帧。默认优先读取 EMA，使用 `--weights live` 可选择在线权重。等强实验将路径中的 `stage2` 改为 `stage2_equal`。

```bash
mkdir -p output
.venv/bin/python train_large.py --config configs/train_maskdists.json render \
  --checkpoint output/MaskDISTS/stage2/last \
  --proxy input/proxy.mp4 --reference input/first.png \
  --output output/render.mp4
```

可重复附加 `--extra 37=input/frame37.png` 等参数，帧从 0 开始计数。第二阶段主要面向仅首帧推理。逐像素硬固定作用于编码前的图像，MP4 有损压缩可能改变像素。

## 测试与代码入口

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python scripts/cpu_smoke.py
```

CPU 小模型测试使用真实分片和视觉权重。`scripts/cpu_endpoint.py` 可在缩小空间尺寸下检查真实 5B 模型的端点梯度。缩小尺寸的数值仅用于排查计算链路。

| 模块 | 入口 |
| --- | --- |
| 训练、验证和恢复 | [train_large.py](train_large.py) · [training_recovery.py](training_recovery.py) · [validation.py](validation.py) |
| 视频拆分、掩码和监督 | [solar_pairs.py](solar_pairs.py) · [mask_conditions.py](mask_conditions.py) · [mask_bridge.py](mask_bridge.py) |
| VAE 重算与 DISTS | [gpu_vae_recompute.py](gpu_vae_recompute.py) · [video_dists.py](video_dists.py) |
| DiT、精度与优化器 | [wan_velocity.py](wan_velocity.py) · [large_dit.py](large_dit.py) · [forward_precision.py](forward_precision.py) · [bf16_adamw.py](bf16_adamw.py) |
| 批量和指标 | [training_microbatch.py](training_microbatch.py) · [step_metrics.py](step_metrics.py) |

</details>
