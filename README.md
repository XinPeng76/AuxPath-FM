# AuxPath Flow Matchingyy

This repository is built upon the official implementation of *Flow Matching in Latent Space*.
We simplify the codebase and focus on **ImageNet-1000 latent generation**.

⚠️ **Current status:**
We only release the **training logic related to auxiliary variable $\eta$ (AuxPath)**.
Full training pipeline and pretrained checkpoints will be released after paper acceptance.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Dataset

We use **ImageNet-1000**:

```bash
/path/to/imagenet/
    train/
    val/
```

---

## Training (Partial Release)

We currently release the **core auxiliary path construction**, where the terminal noise $\eta$ is sampled from different distributions:

```python
if eta_type == 'Gaussian':
    xT = torch.randn_like(x)
elif eta_type == 'Uniform':
    xT = torch.randint(0, 2, x.shape) * 2 - 1
    xT = xT.to(device)
elif eta_type == 'Random':
    xT = torch.randint(0, 2, x.shape) * 2 - 1
    xT = xT.to(device)
elif eta_type == "Laplace":
    xT = torch.distributions.Laplace(0, 1).sample(x.shape).to(device)
else:
    raise ValueError("Invalid eta_type")
```
### Run training

```bash
python train_imagenet256_DIT_AFM.py \
  --lr 2e-5 \
  --ema_decay 0.9999 \
  --batch_size 128 \
  --total_steps 300001 \
  --save_step 20000
```

### Notes

This module defines different choices of auxiliary distribution ( p_\eta ), enabling flexible probability paths in AuxPath Flow Matching.

---

## Sampling

Sampling scripts will be released together with the full pipeline.

---

## Method Overview

We construct trajectories as:

[
X_t = a(t)X_1 + b(t)X_0 + c(t)\eta
]

where $\eta$ is drawn from flexible distributions (Gaussian, Uniform, Laplace, etc.), allowing richer path modeling.

---

## Release Plan

* ✅ Auxiliary path design (this repo)
* ⏳ Full training code
* ⏳ Pretrained checkpoints
* ⏳ Evaluation scripts

---

## Acknowledgments

This codebase is adapted from *Flow Matching in Latent Space* and related works.

---

## Contact

Please open an issue if you have questions.
