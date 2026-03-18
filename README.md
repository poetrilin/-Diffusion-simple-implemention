# Simple DDPM and LDM with PyTorch
 
 Simple Lab for Study.

- DDPM：直接在图像空间中学习 MNIST 或 FashionMNIST 的扩散生成。
- LDM：先训练卷积自编码器，再在潜变量空间中训练扩散模型。
- Conditional Flow Matching：学习带类别条件的连续速度场，并支持切换 `Simple` 或 `DiT` 骨干。
 

## Train DDPM

```bash
python train_ddpm.py --dataset mnist --epochs 10 --batch-size 128
```
训练完成后会在 outputs/ddpm 下看到：
- ddpm.pt：模型权重
- samples_epoch_XXX.png：每个 epoch 的采样结果

##  LDM

```bash
python train_ldm.py --dataset mnist --ae-epochs 8 --diffusion-epochs 10 --batch-size 128
```

训练完成后会在 outputs/ldm 下看到：

- ldm.pt：自编码器和潜空间扩散模型的联合 checkpoint
- recon_epoch_XXX.png：自编码器重建对比图
- samples_epoch_XXX.png：潜空间采样结果

## 单独采样

```bash
python sample_ddpm.py --checkpoint outputs/ddpm/ddpm.pt --num-samples 16
python sample_ldm.py --checkpoint outputs/ldm/ldm.pt --num-samples 16
```

## 训练 Conditional Flow Matching

```bash
python train_flow_matching.py --dataset mnist --model simple --epochs 10 --batch-size 128
python train_flow_matching.py --dataset mnist --model dit --epochs 10 --batch-size 128 --dit-depth 8 --dit-hidden-dim 384
```

训练完成后会在 outputs/cfm 下看到：

- cfm.pt：模型权重
- samples_epoch_XXX.png：每个 epoch 的采样结果

## Conditional Flow Matching 单独采样

```bash
python sample_flow_matching.py --checkpoint outputs/cfm/cfm.pt --num-samples 16 --steps 64 --solver heun --guidance-scale 3.0
python sample_flow_matching.py --checkpoint outputs/cfm/cfm.pt --num-samples 16 --labels 0 --steps 64
```

## 实验建议

- 若只想快速验证流程，优先使用 MNIST。 
- 若想观察 LDM 的优势，可以对比图像空间 DDPM 与潜空间扩散每轮采样速度和结果平滑程度。

## 理论文档 

TODO