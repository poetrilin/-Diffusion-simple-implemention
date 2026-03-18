# Conditional Flow Matching 实现与 DiT 切换说明

本文档对应本仓库的 `train_flow_matching.py`、`sample_flow_matching.py` 与 `diffusion/flow_matching.py`。

当前版本已支持：

- Conditional Flow Matching（类别条件）
- Classifier-Free Guidance（CFG）
- Euler / Heun 两种采样求解器
- `simple` / `dit` 两种可切换速度场骨干

## 1. 什么是 Flow Matching

Flow Matching（FM）把生成建模写成连续时间常微分方程（ODE）的速度场学习问题。

设数据样本为 $x_1 \sim p_{data}$，噪声样本为 $x_0 \sim \mathcal{N}(0, I)$，定义一条连接噪声与数据的路径：

$$
x_t = (1-t)x_0 + tx_1, \quad t \in [0, 1]
$$

该路径的真实速度场是常数：

$$
\frac{d x_t}{d t} = x_1 - x_0
$$

我们训练网络 $v_\theta(x_t, t)$ 去拟合这个速度：

$$
\mathcal{L}_{FM} = \mathbb{E}_{x_0, x_1, t}\left[\left\|v_\theta(x_t, t) - (x_1-x_0)\right\|_2^2\right]
$$

训练后，从噪声 $x(0) \sim \mathcal{N}(0, I)$ 出发，积分 ODE：

$$
\frac{d x}{d t} = v_\theta(x, t)
$$

即可得到生成样本 $x(1)$。

## 2. 本仓库实现说明

### 2.1 代码位置

- `diffusion/flow_matching.py`：CFM 损失、CFG 与 Euler/Heun 采样
- `train_flow_matching.py`：训练脚本
- `sample_flow_matching.py`：加载 checkpoint 采样
- `diffusion/modules.py`：`ConditionalSimpleDenoiser` 与 `ConditionalDiT`

### 2.2 模型结构

当前实现提供两种速度场网络：

- `ConditionalSimpleDenoiser`：卷积残差结构，训练快、适合教学与快速验证。
- `ConditionalDiT`：轻量 DiT-like Transformer 骨干，便于尝试更现代架构。

网络输入是 `(x_t, t, y)`，其中 $y$ 为类别标签。训练时通过 label dropout 形成无条件分支，配合 CFG 采样。

### 2.3 采样器

当前实现支持显式 Euler 与 Heun：

$$
x_{k+1} = x_k + \Delta t \cdot v_\theta(x_k, t_k)
$$

Heun 在同样步数下通常比 Euler 误差更低，默认更推荐使用。

## 3. 快速运行

### 3.1 训练

```bash
python train_flow_matching.py --dataset mnist --model simple --epochs 10 --batch-size 128
python train_flow_matching.py --dataset mnist --model dit --epochs 10 --batch-size 128 --dit-depth 8 --dit-hidden-dim 384
```

输出目录：`outputs/cfm`

- `cfm.pt`
- `samples_epoch_XXX.png`

### 3.2 采样

```bash
python sample_flow_matching.py --checkpoint outputs/cfm/cfm.pt --num-samples 16 --steps 64 --solver heun --guidance-scale 3.0
python sample_flow_matching.py --checkpoint outputs/cfm/cfm.pt --num-samples 16 --labels 0 --steps 64
```

`--labels` 支持单个标签或逗号分隔列表：

- `--labels 3`：全部采样为类别 3
- `--labels 0,1,2,3,...`：逐样本指定标签

## 4. 与 DDPM 的直观差别

- DDPM：离散时间马尔可夫反向链，通常要几十到上千步采样。
- FM：直接学习连续速度场，天然支持 ODE 求解器，采样步数和速度有更灵活权衡。
- 在工程上，FM 经常与更高阶求解器搭配，以更少步数达到可用质量。

## 5.  可优化方向 

### 5.1 更好的 ODE 求解器

把 Euler 换成 Heun / RK4 / DPM-Solver 风格方法，可在相同步数下提高质量，或在相同质量下降低步数。

推荐优先级：高。

### 5.2 时间采样与损失重加权

当前 $t \sim U[0,1]$。实践里常见改进：

- 对困难区间（接近 0 或 1）进行非均匀采样；
- 对不同 $t$ 的误差做权重重标定。

这通常能改善细节与稳定性。

### 5.3 更强 backbone（U-Net/DiT）

`SimpleDenoiser` 仅适合教学。把速度网络替换成 U-Net 或 DiT（Transformer）是性能上限提升最大的途径。

推荐优先级：高。

### 5.4 Latent Flow Matching

先做自编码压缩，再在潜空间做 FM（类似 LDM 思路），可显著降低算力需求，提升高分辨率可扩展性。

推荐优先级：高。

### 5.5 条件生成与 Guidance

加入类别/文本条件后，可通过 classifier-free guidance 风格的速度插值提升可控性与保真度。

推荐优先级：中高。

### 5.6 一致性蒸馏与少步采样

把多步 ODE 轨迹蒸馏到极少步甚至一步模型，是近年部署端重点方向，能显著降低推理延迟。

推荐优先级：中。

### 5.7 训练稳定与效率工程

- EMA（指数滑动平均）参数
- 混合精度（AMP / BF16）
- 梯度裁剪
- xFormers/FlashAttention（若用 Transformer backbone）

这些对大模型和长训练非常关键。

## 6. 可执行的下一步改造建议

1. 把 `sample` 从 Euler 升级为 Heun（改动最小，收益明显）。
2. 在 `p_losses` 中加入时间重加权（保留默认关闭）。
3. 新增 `train_latent_flow_matching.py`，复用现有 `ConvAutoencoder`。
4. 引入 EMA 并在采样时使用 EMA 权重。

---

如果你愿意，下一步可以继续补：

1. EMA 权重保存与采样。
2. 时间重加权损失（可开关）。
3. Latent Conditional Flow Matching 版本。
