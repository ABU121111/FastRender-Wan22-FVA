# 从白模视频到 RGB 输出

[首页](../README.md) · [默认参数](../configs/train_maskdists.json) · [等强参数](../configs/train_maskdists_equal.json) · [数据](data.md)

## 1. 样本和两轮参考帧

每条样本由白模代理视频 $P$、目标渲染视频 $Y$ 和 RGB 首帧组成。有效帧编号为 $0,\ldots,157$。按 `SHA256("42:<视频 ID>")` 的字节序排序，前 9,600 条用于第一阶段，后 20,997 条用于第二阶段。训练顺序按轮次重新打乱。

第一阶段以视频 ID 和种子为依据，从 1 至 6 中无放回抽取两次参考帧数，分别对应两轮。参考集合 $K$ 必含首帧，$m_t=\mathbf{1}[t\in K]$。抽到 1 时只给首帧。额外给 1 帧时在末帧和内部随机帧间等概率选择。额外给 2 至 5 帧时等概率采用全局随机、分段各抽一帧或连续区间。第二阶段固定 $K=\{0\}$。

已知帧的颜色来自真实 RGB。额外帧逐张独立编码，不从完整目标视频的 latent 中切取。原白模序列保留，额外条件通过单独的投影加入 DiT。实现见 [mask_conditions.py](../mask_conditions.py) 和 [mask_bridge.py](../mask_bridge.py)。

## 2. 编码、显式标签和单步预测

像素归一化到 $[-1,1]$。复制最后一帧 3 次补至 161 帧，以适配 Wan 因果 VAE。首帧单独成组，其后每 4 帧一组。视频 latent 形状为 $[B,48,41,48,84]$。记冻结的编码器为 $E$，首帧替换算子为 $F(z,a)=[a,z_{1:}]$。

```math
a=E(R_0),\qquad z_P=E(P_{\mathrm{pad}}),\qquad z_Y=E(Y_{\mathrm{pad}}),\qquad z_{\mathrm{in}}=F(z_P,a).
```

对每个非首帧组，将 4 个对应的单帧 RGB latent 按顺序拼接，未知帧的输入为零，再加 4 个二值标签通道。共 $4\times48+4=196$ 通道。无偏置、零初始化的三维卷积以 $(1,2,2)$ 的卷积核和步长投影到 3072 维，与非首帧 patch embedding 相加。第一阶段随 DiT 更新投影，第二阶段冻结投影。仅有首帧时额外条件贡献为零。

两个阶段均取代理插值进度 $p=0$，`bridge_sigma=0`。Wan 时间步为首帧 0、其余位置 660。更新步长 0.66 与代理插值进度是两个不同的量。文本上下文为单个全零向量。

```math
v=v_\theta(z_{\mathrm{in}},t,C),\qquad
\hat z=F(z_{\mathrm{in}}-0.66\,v,a),\qquad
\hat Y=D(\hat z)_{0:158}.
```

解码器 $D$ 的参数冻结，梯度仍从预测视频回传到 $\hat z$。推理输出对 $t\in K$ 直接复制输入 RGB，其他位置保留 $\hat Y_t$。已知帧的硬固定发生在视频压缩之前。

## 3. 有效位置与第一阶段损失

设 $U=\{0,\ldots,157\}\setminus K$。第 $g$ 个非首帧组包含有效位置 $G_g=\{4g-3,\ldots,4g\}\cap\{1,\ldots,157\}$。首组权重为 0，其他组按下式计算。

```math
w_0=0,\qquad w_g=\mathbf{1}[G_g\cap K=\varnothing]\,\frac{|G_g|}{4}.
```

若第 157 帧未知，最后一组权重为 0.25。包含已知帧的混合组跳过直接 latent 监督，其中未知帧仍参与像素监督。给定两个形状相同的特征张量，定义按组加权的均方差，组内平均覆盖通道与空间维度。

```math
M(A,B)=\frac{\sum_g w_g\,\mathrm{mean}((A_g-B_g)^2)}{\sum_g w_g}.
```

```math
L_z=M(\hat z,z_Y),\qquad
L_1=\frac{1}{|U|}\sum_{t\in U}\mathrm{mean}(|\hat Y_t-Y_t|),\qquad
L_{\mathrm{stage1}}=L_z+L_1.
```

## 4. 第二阶段视觉监督

**Decoder bottleneck** 取 Wan VAE 的 `decoder.middle` 输出。预测端复用解码路径中已有的中间特征 $B(\hat z)$。目标端使用独立因果缓存，只运行到瓶颈，且不构建反向图。

```math
L_B=M(B(\hat z),B(z_Y)).
```

**完整 DISTS** 对所有未知有效帧逐帧比较。默认使用整幅原图，先将像素映射至 $[0,1]$，再用 ImageNet 标准化后的图像进入冻结的 VGG16。包含原 RGB 和五级 VGG 特征，最大池化位置使用 L2 池化。对任意帧的第 $i$ 个特征通道，令预测与目标特征图为 $x_i,y_i$。均值、中心方差在整幅特征图的空间维度上计算。$a_i,b_i$ 为 DISTS 官方权重，联合归一化后总和为 1。

```math
d_t=\sum_i\left[
a_i\frac{(\mu_{x_i}-\mu_{y_i})^2}{\mu_{x_i}^2+\mu_{y_i}^2+\epsilon}
+b_i\frac{\mathrm{Var}(x_i-y_i)}{\mathrm{Var}(x_i)+\mathrm{Var}(y_i)+\epsilon}
\right],\qquad \epsilon=10^{-6}.
```

第一项衡量纹理统计差别，第二项衡量结构差别。每张图的空间统计独立完成，157 张图取算术平均。DISTS 本身不显式度量跨帧运动。实现见 [video_dists.py](../video_dists.py)。

```math
L_D=\frac{1}{|U|}\sum_{t\in U}d_t,\qquad
L_{\mathrm{stage2}}=0.2\,L_z+L_1+\lambda_B L_B+\lambda_D L_D.
```

## 梯度校准

第二阶段启动时用第一阶段在线权重预测 8 条样本。默认八卡每卡负责一条。在预测 latent 上分别对三个视觉项求梯度，排除固定的首帧，计算其余部分的二范数 $g_{i,j}$。此过程不更新 DiT。对 $j\in\{B,D\}$ 分别求比值中位数。

```math
\lambda_j=r_j\,\mathrm{median}_i\left(\frac{g_{i,1}}{g_{i,j}}\right).
```

- 默认 $(r_B,r_D)=(0.30,0.50)$，等强实验为 $(1,1)$。它们是梯度目标。系数随校准样本确定，允许超过 1。校准后训练期间固定系数，每条样本的实际梯度比例会波动。
- `visual_weights.json` 中 `norms` 每行依次为 L1、Decoder、DISTS 的原始梯度范数。`weights` 为两个系数。`weighted_ratios_to_l1` 记录逐样本比例，`within_unit_interval` 记录系数是否在 0 到 1 内。恢复训练时直接读取原文件。
- 非有限或过小的校准梯度会触发报错。训练日志中的 `grad_norm` 是四项合并后、裁剪前的全局参数梯度范数。它与上述端点梯度范数测量的位置不同。

## 训练中的分项梯度比

[gradient_ratios.py](../gradient_ratios.py) 使用和校准相同的端点，令 $z'$ 表示预测 latent 去掉固定首帧后的部分。两阶段都记录 latent MSE 和 L1，第二阶段增加 Decoder、DISTS。采用本阶段实际使用的系数 $\lambda_j$，其中 $\lambda_1=1$，第一阶段 $\lambda_z=1$，第二阶段 $\lambda_z=0.2$。第二阶段日志保留未加权的 `latent_loss`，同时用 `latent_weighted` 记录实际贡献，`grad_ratio_latent` 只应用一次对应系数。

```math
r_j^{\mathrm{obs}} = \frac{|\lambda_j|\,\lVert\nabla_{z'} L_j\rVert_2}{\lVert\nabla_{z'} L_1\rVert_2}.
```

正式训练默认在第 1 步、`save_every` 的整数倍和最后一步测量。取 rank 0 首条真实样本，沿用其参考帧、掩码、目标视频和当步 DISTS 尺度。以更新前的预测副本为输入，更新完成后只重算冻结的损失分支。各项分别对独立的 latent 叶子张量反传。不会重新运行 DiT，测量不进入训练梯度、裁剪、优化器、EMA 或系数校准。测量时隔离 PyTorch 随机数状态。该值是单样本端点比值，不能代表全局批量或 DiT 各参数的梯度比。

`metrics/*.jsonl` 中的字段为 `grad_ratio_latent`、`grad_ratio_rgb_l1`、`grad_ratio_decoder` 和 `grad_ratio_dists`。若基准范数为零或非有限数，对应比值记作 `null`。未测量步不填充旧值。日志测量失败时给出警告并跳过本次数据。原有 `grad_norm` 仍然是裁剪前的合并参数梯度范数。

抽样步骤额外消耗解码、显存和反传时间，其他卡可能等待主卡。`step_time_s` 的训练计时在额外测量前结束。预检与单卡测速默认关闭该采样。设置环境变量 `GRAD_RATIO_EVERY=N` 可指定正整数间隔，取 0 完全关闭此日志，不改变现有检查点配置签名。

## 5. 优化、显存和验证

每卡每次前后向处理 1 条视频，每步累积 2 次，共 8 卡。第一阶段每轮 600 步。第二阶段每轮 1,313 步，最后一批仅 5 个真实样本，其余位置填零权重样本以保持各卡同步。尾批按有效数量归一化。BF16 AdamW 使用随机舍入，权重衰减 0.01，参数梯度全局范数裁剪阈值 1，EMA 衰减 0.995。

| 参数 | 默认值 | 生效方式 |
| --- | --- | --- |
| `memory_limit_gib` / `allocator_reserve_gib` | 80 / 0 | 上限取配置与 CUDA 可见总容量中较小者，不额外预留 |
| `vae_encoder_chunk_size` / `decoder_chunk_size` | 2 / 2 | 首帧单独处理，其后每次处理两个 latent 时间组 |
| `decoder_gpu_cache_tail` / `decoder_max_gpu_cache_tail` | 2 / 6 | 八卡开始或恢复后第 2 至 6 步，按最忙卡的实测峰值和缓存组大小逐步增加驻留组 |
| `decoder_prefetch_cache` | true | 早期因果缓存放锁页主机内存，反向时预取 |
| `decoder_retain_lowres_stages` | 1 | 重算时保留一级低分辨率激活 |
| `checkpoint_endpoint` / `dit_retained_tail_blocks` | true / 0 | 重算端点与全部 DiT 块，结合 FSDP2 和 BF16 FlashAttention |
| `dists.microbatch` / `scale_schedule` | 2 / [1] | 每次两帧，卷积用 BF16，统计用 FP32，分批计算 RGB 梯度后统一传回 VAE |

如果显存紧张，可先把 `decoder_max_gpu_cache_tail` 固定到初始值，或调整解码块到 1。将 `scale_schedule` 设为 `[2,2,2,1]` 会让前三步 DISTS 使用半尺寸整图、第四步用原图，周期重复。这项设置会改变监督尺度。变更训练配置时建议使用新的输出目录。

检查点、EMA 推理与续训命令见[首页](../README.md)。
