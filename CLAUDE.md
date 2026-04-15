# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CPR (Cascade Patch Retrieval) is a PyTorch framework for industrial anomaly detection and localization, implementing "Target Before Shooting: Accurate Anomaly Detection and Localization Under One Millisecond via Cascade Patch Retrieval" (IEEE TIP 2024). It uses a cascade of global retrieval followed by local patch matching to achieve sub-millisecond inference. Supports MVTec AD, MVTec 3D, and BTAD datasets.

## Environment Setup

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

Key dependencies: torch, torchvision, torchmetrics==0.10.3, timm, kornia, scikit-learn, imgaug, einops, loguru.

## Preprocessing Pipeline (must run before training)

Three sequential steps build the data needed for training:

```bash
# 1. Generate foreground masks (LDA-based object/background classification)
python tools/generate_foreground.py -fd log/foreground_mvtec_DenseNet_features.denseblock1_320

# 2. Build global retrieval index (K-means + histogram similarity search)
python tools/generate_retrieval.py

# 3. Generate synthetic anomaly training data (Perlin noise + DTD texture blending)
python tools/generate_synthetic_data.py -fd log/foreground_mvtec_DenseNet_features.denseblock1_320
```

## Training and Testing

```bash
# Train all categories (textures: 500 steps, objects: 40,000 steps)
bash train.sh

# Train specific categories
python train.py \
  -lp log/mvtec_train \
  --sub-categories bottle cable capsule \
  -fd ./log/foreground_mvtec_DenseNet_features.denseblock1_320/ \
  --steps 40000 \
  -tps 2000 \
  --data-dir log/synthetic_mvtec_640_12000_True_jpg

# Test/evaluate
python test.py \
  -fd log/foreground_mvtec_DenseNet_features.denseblock1_320/ \
  --checkpoints weights/{category}.pth
```

Common flags: `-dn` dataset name (mvtec/mvtec_3d/btad), `-ss` scales (default [4,8]), `-kn` K-nearest (default 10), `-r` resize (default 320), `-bs` batch size (default 32), `-lr` learning rate (default 1e-3), `-pm` pretrained model (DenseNet/EfficientNet/ResNet), `-rs` region sizes (default [3,1]).

There is no test suite or linter. Validation runs during training via `-tps` (test-per-steps). Metrics: PRO, AP, Pixel-AUC, Image-AUC.

## Architecture

**Cascade pipeline:**

1. **Feature extraction** — Frozen pretrained CNN (DenseNet201 default) with hook-based multi-scale feature capture at specified layers
2. **ForegroundEstimateBranch (`models/feb.py`)** — K-means clustering on training features → LDA classifier → foreground probability maps. Used to constrain anomalies to object regions
3. **GlobalRetrievalBranch (`models/grb.py`)** — K-means quantization → block-wise histogram encoding → KL divergence/L2 similarity search. Retrieves K-nearest normal training images for each test image
4. **Synthetic data generation (`tools/generate_synthetic_data.py`)** — Perlin noise masks + DTD texture blending creates 12,000 (image, mask) pairs per category, filtered to foreground regions for object categories
5. **LocalRetrievalBranch (in `models/__init__.py`)** — Inception-based module producing 384-D normalized descriptors, trained with contrastive loss on synthetic data
6. **Inference** — Retrieved neighbors → unfold-based patch matching (L2 distance) → multi-scale score aggregation → Gaussian smoothing + foreground weighting → anomaly map

**Key modules in `models/`:**
- `__init__.py` — `FeatureExtractor` (hook-based), `BaseModel` (frozen backbone), `CPR` (main model wrapping backbone + LocalRetrievalBranch), `LocalRetrievalBranch` (Inception → 1×1 conv → normalized descriptors)
- `feb.py` — `ForegroundEstimateBranch`: LDA-based foreground prediction with scale-normalized 1×1 conv weights
- `grb.py` — `GlobalRetrievalBranch`: K-means + histogram encoding for global image-level retrieval

**Training (`train.py`):** Contrastive loss with margins α_p=0.8 (positive), α_n=-0.2 (negative). Uses `InfiniteSampler` for epoch-free iteration. TensorBoard logging.

**Dataset (`dataset/base.py`):** `CPRDataset` loads synthetic anomalies, retrieval results (JSON), and foreground masks. `ContrastivePoints` samples per-pixel positive/negative/anomaly training points.

**Evaluation (`metrics.py`):** PRO (Per-Region Overlap, FPR limit 0.3), AP, Pixel-AUC, Image-AUC. Both NumPy and torchmetrics implementations.
