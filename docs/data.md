# 环境、权重和训练数据

[返回首页](../README.md) · [FVA 训练方法](fva.md) · [旧掩码版训练方法](training.md)

下面的命令在 Linux 项目根目录执行。已具备上游项目环境时，可直接复用 `.venv`，或设置 `export PYTHON=/path/to/venv/bin/python` 供训练启动器使用。脚本中的相对路径以仓库根目录为准。

## Python 环境

单卡实测环境为 Python 3.12.15、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128，GPU 为 NVIDIA A800-SXM4-80GB。新环境可按下面的顺序安装。依赖文件固定了 DiffSynth-Studio 提交，安装时需要 Git。模型训练采用 PyTorch SDPA 的 BF16 FlashAttention 后端。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

启动器默认设置 `DIFFSYNTH_SKIP_DOWNLOAD=True`、`HF_HUB_OFFLINE=1` 和 `WANDB_MODE=disabled`。训练从本地文件读取权重和视频。VAE 因果缓存会使用锁页主机内存，正式训练前应核实主机内存、磁盘吞吐和本地输出空间。

## 目录布局

```text
models/
  Wan2.2-TI2V-5B/
    diffusion_pytorch_model.safetensors.index.json
    diffusion_pytorch_model-00001-of-00003.safetensors
    diffusion_pytorch_model-00002-of-00003.safetensors
    diffusion_pytorch_model-00003-of-00003.safetensors
    Wan2.2_VAE.pth
  vgg16.pth
  dists.pt
data/FastRender/
  train/magpie/
    magpie-00000.tar
    ...
    magpie-00179.tar
  validation/magpie/
    scene09_player1_029250/
      condition.mp4
      render.mp4
      first_frame.png
    ...
```

### 模型

- 从 [Wan2.2-TI2V-5B](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B) 使用索引、索引列出的全部 DiT 分片和 Wan2.2 VAE。无需 T5、CLIP 或 DINO 权重。
- 第二阶段 VGG16 使用 [torchvision vgg16-397923af.pth](https://download.pytorch.org/models/vgg16-397923af.pth)，保存成 `models/vgg16.pth`。支持完整文件，或只含 `features.*` 的 26 个卷积权重和偏置张量的精简文件。
- 第二阶段 DISTS 使用[官方 DISTS 仓库](https://github.com/dingkeyan93/DISTS)的 `DISTS_pytorch/weights.pt`，保存成 `models/dists.pt`。`alpha` 和 `beta` 各含 1,475 个权重。项目内的 [video_dists.py](../video_dists.py) 直接实现所需计算，无需安装另一个 DISTS 包。

实测原文件 SHA-256 如下。重新保存的精简权重文件具有不同的文件哈希。

```text
397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0  models/vgg16.pth
f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218  models/dists.pt
```

在权重已经齐全的机器上，可把额外的视觉权重导出到新目录。

```bash
.venv/bin/python scripts/export_loss_weights.py logs/offline
```

将 `logs/offline/models/` 下的两个文件放入新机器的 `models/`。导出时会拒绝覆盖同名文件。

### 数据与划分

沿用 [SolarRenderer-Data](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data/tree/607df0191a6b928694a4abb226e262a279105f3b) 的 Magpie 布局。正式模式使用 [180 个分片](../configs/magpie_all_shards.json)，按唯一视频 ID 校验总量 30,597。预检和计时使用 [00129 分片](../configs/magpie_preflight_shards.json)，共 170 条，按相同规则划分为 80 与 90 条。

每个未压缩 tar 中，每个 ID 对应 `<id>.json`、`<id>.condition.mp4`、`<id>.render.mp4` 和 `<id>.first_frame.png`。输入与目标需对齐，均为原始 1344×768、24 FPS、158 帧。训练分片内的首帧 PNG 也应为此尺寸。代码检查对应帧时间戳，允许误差不超过半帧。默认禁用文本，元数据里的文本字段不参与训练。

验证目录需包含配置中列出的 5 个固定案例。官方留出集的 PNG 可能为 1920×1080，验证时改读配对渲染视频第 0 帧以保持原分辨率。若验证文件已经齐全，直接复用。只有需要另行获取官方验证文件时，才运行 `.venv/bin/python validation.py`，此命令会联网读取验证索引和媒体。

## 开跑前检查

以下命令只检查本地文件，无需启动 GPU。单分片预检机器可以跳过全量检查。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("configs/train_maskdists.json").read_text())
model = Path(cfg["model_dir"])
index = model / "diffusion_pytorch_model.safetensors.index.json"
shards = set(json.loads(index.read_text())["weight_map"].values())
visual = cfg["curriculum"]["stage2"]["dists"]
files = [model / name for name in shards]
files.extend([model / "Wan2.2_VAE.pth", Path(visual["vgg"]), Path(visual["weights"])])
train = json.loads(Path(cfg["selected_shards"]).read_text())
files.extend(Path(cfg["dataset_dir"]) / name for name in train)
val = cfg["validation"]
files.extend(Path(val["data_dir"]) / key / f for key in val["cases"]
             for f in ("condition.mp4", "render.mp4", "first_frame.png"))
missing = [str(p) for p in files if not p.is_file() or not p.stat().st_size]
print(f"{len(train)} training shards, {len(val['cases'])} validation cases, {len(missing)} missing files")
if missing:
    raise SystemExit("\n".join(missing))
PY
```

文件存在性检查不解码视频。首次部署时再运行[单卡预检](../README.md#单卡预检与性能)，以验证模型加载、真实样本、梯度和阶段交接。
