# Orthogonal Implicit Neural Representation for Sparse-Slice 3D FIB-SEM Reconstruction with SDF-Based Segmentation

[![Journal](https://img.shields.io/badge/Journal-npj%20Computational%20Materials-blue.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

Official PyTorch implementation of **"Orthogonal implicit neural representation for sparse-slice 3D FIB-SEM reconstruction with SDF-based segmentation"**.

## Overview

Focused ion beam scanning electron microscopy (FIB-SEM) serial sectioning provides nanometer-scale 3D characterization of porous functional materials, yet dense axial milling incurs long acquisition times and high electron-beam radiation doses. 

We present an **orthogonal implicit neural representation (INR)** framework centered on sparse-slice 3D FIB-SEM reconstruction ($4\times$ to $8\times$ axial sparsity relative to the native $15\mathrm{\ nm}$ slicing pitch), with a dedicated downstream **Signed Distance Field (SDF)** extension for topologically consistent 3D segmentation:
1. **Stage I — Self-Supervised Orthogonal Feature Learning ($\mathbf{E}_{\boldsymbol{\phi}}$):** Pre-trains a shared convolutional encoder and cross-patch predictor directly on orthogonal $XZ/YZ$ cross-sections via stop-gradient cosine similarity loss without manual labels.
2. **Stage II (Primary) — Sparse-Slice 3D Micrograph Reconstruction ($f_{\theta_{\mathrm{img}}}$):** Decodes continuous 3D electron-scattering intensities $\hat{I}(\mathbf{x})$ along orthogonal axial planes without relying on lateral-to-axial isotropy assumptions, enabling high-fidelity $4\times/8\times$ recovery and zero-shot transfer across unseen material systems.
3. **Stage II (Downstream) — Continuous 3D SDF Segmentation ($f_{\theta_{\mathrm{sdf}}}$):** Extends the orthogonal representation to regress a continuous Euclidean signed distance field $\hat{S}(\mathbf{x})$, suppressing "pore-back" (shine-through) artifacts and preserving macroscopic porosity ($\phi$), specific surface area (SSA), and continuous pore size distribution (PSD).

---

## Repository Structure

```text
├── configs/                        # Hyperparameter & dataset YAML configurations
├── data_prep/
│   ├── generate_anisotropic_sdf.py # 8:2 axial split & anisotropic 3D EDT SDF generation (10x10x15 nm³)
│   └── simulate_sparse_stack.py    # Axial subsampling (4x / 8x) and degradation simulation
├── models/
│   ├── encoder.py                  # Shared orthogonal feature encoder E_phi & predictor P_psi
│   └── inr_decoder.py              # Coordinate-conditioned MLPs (SEM Image INR & Geometry SDF-INR)
├── train_stage1_ssl.py             # Stage I self-supervised orthogonal pre-training
├── train_stage2_recon.py           # Stage II primary SEM micrograph reconstruction training
├── train_stage2_sdf.py             # Stage II downstream continuous 3D SDF segmentation training
├── infer_volume.py                 # Whole-volume coordinate querying & zero-level-set extraction
├── eval_cv_metrics.py              # PSNR, MAE, FSIM, LPIPS, and slice-wise IoU/Recall/Precision
├── eval_materials_3d.py            # 3D porosity, anisotropic Marching Cubes SSA, and PoreSpy PSD
├── requirements.txt                # Python dependencies
└── LICENSE                         # MIT License
```

---

## Environment Installation

### Tested Environment
All training, inference, and quantitative evaluations in this study were conducted in the following environment:
* **OS:** Linux (Ubuntu 22.04)
* **GPU:** NVIDIA H100 (80 GB)
* **Python / Framework:** Python 3.10, PyTorch 2.x (CUDA 11.8 / 12.x)  <!-- 请替换为你的实际版本号 -->

*(Note: Minimum hardware requirements have not been systematically benchmarked. Because Stage II performs coordinate-wise querying, inference can be run in chunks on GPUs with smaller memory footprints.)*

### Conda Setup
This codebase is built upon the environment configuration of [vEMINR](https://doi.org/10.1002/advs.202511922), with additional dependencies for perceptual metrics (`lpips`, `piq`) and 3D porous media quantification (`porespy`, `scikit-image`).

```bash
# 1. Clone the repository
git clone [https://github.com/USERNAME/REPO_NAME.git](https://github.com/USERNAME/REPO_NAME.git)
cd REPO_NAME

# 2. Create and activate a fresh Conda environment
conda create -n ortho_inr python=3.10 -y
conda activate ortho_inr

# 3. Install PyTorch matching your local CUDA driver
# (Refer to [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) if using a different CUDA version)
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)

# 4. Install remaining dependencies
pip install -r requirements.txt
```

---

## Dataset Preparation

### 1. Benchmark Datasets
* **Porous BCFZY Ceramic Electrodes (Generated in this study):** Four $\mathrm{BaCo_{0.4}Fe_{0.4}Zr_{0.1}Y_{0.1}O_{3-\delta}}$ (BCFZY) specimens ball-milled for `15 min`, `30 min`, `1.5 h`, and `2 h`, imaged via 3D FIB-SEM at a native voxel spacing of **$10 \times 10 \times 15\mathrm{\ nm^3}$** ($X \times Y \times Z$). Available on Zenodo: [`https://doi.org/10.5281/zenodo.XXXXXXX`](https://doi.org/10.5281/zenodo.XXXXXXX).
  * *Micrograph Reconstruction Split:* `15 min`, `1.5 h`, and `2 h` volumes for training; held-out `30 min` volume for unseen testing ($4\times = 60\mathrm{\ nm}$, $8\times = 120\mathrm{\ nm}$).
  * *Downstream Segmentation Split:* `15 min`, `1.5 h`, and `2 h` annotated volumes partitioned into spatially isolated contiguous axial blocks (`80%` top slices for training, `20%` bottom slices for testing) at $1\times$ and $4\times$ scales.
* **Out-of-Distribution (OOD) Cross-Material Volumes (Zero-Shot Evaluation):** Polymeric filtration membrane, polymeric battery separator, and multi-phase composite battery electrode evaluated at $4\times$ axial sparsity without fine-tuning.

### 2. Directory Layout & Anisotropic SDF Ground-Truth Generation
Organize the downloaded 3D `.tif` stacks as follows:
```text
data/
├── bcfzy/
│   ├── sem/    # 15_min.tif, 30_min.tif, 1.5_h.tif, 2_h.tif
│   └── mask/   # 15_min_mask.tif, 1.5_h_mask.tif, 2_h_mask.tif (1: pore, 0: solid)
└── ood_materials/
    └── sem/    # filtration_membrane.tif, battery_separator.tif, multiphase_electrode.tif
```

To prevent boundary distance leakage across the $8:2$ axial train--test split plane, compute the normalized anisotropic 3D SDF targets ($S_{\mathrm{gt}}(\mathbf{x}) \in [-1, 1]$, where $S_{\mathrm{gt}} < 0$ inside pores and $S_{\mathrm{gt}} > 0$ inside solid) independently within each split sub-volume:
```bash
python data_prep/generate_anisotropic_sdf.py \
    --mask_dir data/bcfzy/mask \
    --out_dir data/bcfzy/sdf_split80_20 \
    --spacing 15.0 10.0 10.0 \
    --split_ratio 0.8
```

---

## Pre-trained Models

Pre-trained checkpoints (`.pth`) are hosted in the [**GitHub Releases (`v1.0.0`)**](https://github.com/USERNAME/REPO_NAME/releases) page. Download and place them under `checkpoints/`:

| Checkpoint File | Stage / Task | Training Data | Description |
| :--- | :--- | :--- | :--- |
| `stage1_encoder_ortho.pth` | Stage I Feature Extractor ($\mathbf{E}_{\boldsymbol{\phi}}$) | BCFZY (`15m, 1.5h, 2h`) | Self-supervised orthogonal $XZ/YZ$ feature backbone |
| `stage2_recon_bcfzy.pth` | Stage II Primary Reconstruction ($f_{\theta_{\mathrm{img}}}$) | BCFZY (`15m, 1.5h, 2h`) | Reconstructs $4\times/8\times$ BCFZY & zero-shot OOD materials |
| `stage2_sdf_15min.pth` | Stage II Downstream SDF ($f_{\theta_{\mathrm{sdf}}}$) | BCFZY `15 min` (top 80%) | Continuous 3D SDF segmentation ($1\times$ & $4\times$ sparsity) |
| `stage2_sdf_1.5h.pth` | Stage II Downstream SDF ($f_{\theta_{\mathrm{sdf}}}$) | BCFZY `1.5 h` (top 80%) | Continuous 3D SDF segmentation ($1\times$ & $4\times$ sparsity) |
| `stage2_sdf_2h.pth` | Stage II Downstream SDF ($f_{\theta_{\mathrm{sdf}}}$) | BCFZY `2 h` (top 80%) | Continuous 3D SDF segmentation ($1\times$ & $4\times$ sparsity) |

---

## Usage: Training, Inference & Evaluation

### 1. Training Pipeline

**Step 1: Self-Supervised Orthogonal Feature Pre-Training (Stage I)**
```bash
python train_stage1_ssl.py \
    --data_dir data/bcfzy/sem \
    --train_samples 15_min 1.5_h 2_h \
    --save_dir checkpoints/stage1
```

**Step 2: Primary Sparse-Slice Micrograph Reconstruction (Stage II — $f_{\theta_{\mathrm{img}}}$)**
```bash
python train_stage2_recon.py \
    --data_dir data/bcfzy/sem \
    --train_samples 15_min 1.5_h 2_h \
    --pretrained_encoder checkpoints/stage1/stage1_encoder_ortho.pth \
    --sparsity_factors 4 8 \
    --save_dir checkpoints/stage2_recon
```

**Step 3: Downstream 3D SDF Segmentation (Stage II — $f_{\theta_{\mathrm{sdf}}}$)**
```bash
python train_stage2_sdf.py \
    --sem_path data/bcfzy/sem/15_min.tif \
    --sdf_dir data/bcfzy/sdf_split80_20/15_min \
    --pretrained_encoder checkpoints/stage1/stage1_encoder_ortho.pth \
    --sparsity_factors 1 4 \
    --save_dir checkpoints/stage2_sdf_15min
```

### 2. Inference (3D Volume Reconstruction & Zero-Level-Set Extraction)

**Reconstruct an unseen or out-of-distribution 3D FIB-SEM stack ($4\times$ or $8\times$ sparse):**
```bash
python infer_volume.py \
    --task recon \
    --input_tif data/bcfzy/sem/30_min.tif \
    --sparsity 4 \
    --checkpoint checkpoints/stage2_recon.pth \
    --out_tif results/30_min_recon_4x.tif
```

**Predict continuous 3D SDF $\hat{S}(\mathbf{x})$, binary mask $\hat{M}(\mathbf{x}) = \mathbb{I}(\hat{S}(\mathbf{x}) \le 0)$, and surface mesh ($\hat{S}(\mathbf{x}) = 0$):**
```bash
python infer_volume.py \
    --task sdf \
    --input_tif data/bcfzy/sem/15_min.tif \
    --sparsity 4 \
    --checkpoint checkpoints/stage2_sdf_15min.pth \
    --spacing 15.0 10.0 10.0 \
    --out_dir results/15_min_sdf_4x
```

### 3. Quantitative & 3D Materials Science Evaluation

**Evaluate micrograph reconstruction quality (PSNR, MAE, FSIM, LPIPS):**
```bash
python eval_cv_metrics.py \
    --task recon \
    --pred_tif results/30_min_recon_4x.tif \
    --gt_tif data/bcfzy/sem/30_min.tif
```

**Evaluate 3D segmentation (IoU, Precision, Recall) and physical descriptors ($\phi$, SSA, PSD):**
```bash
python eval_materials_3d.py \
    --pred_mask results/15_min_sdf_4x/pred_mask.tif \
    --gt_mask data/bcfzy/sdf_split80_20/15_min/test_mask.tif \
    --spacing 15.0 10.0 10.0 \
    --voxel_size_nm 11.45
```

---

## Computational Cost Reference

Measured on a single NVIDIA GPU (24 GB VRAM):
* **Stage I Pre-training:** ~1.5 h
* **Stage II Reconstruction ($f_{\theta_{\mathrm{img}}}$):** ~4.0 h (whole-volume $4\times$ inference takes ~18 s per $500 \times 800 \times 800$ stack)
* **Stage II Downstream SDF ($f_{\theta_{\mathrm{sdf}}}$):** ~2.5 h per specimen (whole-volume coordinate querying takes ~20 s)

---

## Citation

If you find this code or dataset useful in your research, please cite our paper:

```bibtex
@article{Author2026OrthogonalINR,
  title   = {Orthogonal implicit neural representation for sparse-slice 3D FIB-SEM reconstruction with SDF-based segmentation},
  author  = {First Author and Second Author and Third Author},
  journal = {npj Computational Materials (Under Review)},
  year    = {2026}
}
```

---

## Acknowledgements

This work builds upon open-source contributions from [LIIF](https://github.com/yinboc/liif), [SimSiam](https://github.com/facebookresearch/simsiam), [vEMINR](https://doi.org/10.1002/advs.202511922), and [PoreSpy](https://github.com/PMEAL/porespy). We thank the authors for making their codebases publicly available.

## License

This project is released under the [MIT License](LICENSE).
