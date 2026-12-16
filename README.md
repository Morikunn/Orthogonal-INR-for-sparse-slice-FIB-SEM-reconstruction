# Orthogonal Implicit Neural Representation for Sparse-Slice 3D FIB-SEM Reconstruction with SDF-Based Segmentation

[![Journal](https://img.shields.io/badge/Journal-npj%20Computational%20Materials-blue.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C.svg)](https://pytorch.org/)

Official PyTorch implementation of **"Orthogonal implicit neural representation for sparse-slice 3D FIB-SEM reconstruction with SDF-based segmentation"**.

## Overview

Focused ion beam scanning electron microscopy (FIB-SEM) serial sectioning provides nanometer-scale 3D characterization of porous functional materials, yet dense axial milling incurs long acquisition durations and elevated electron-beam radiation damage.

We present an **orthogonal implicit neural representation (INR)** framework centered on sparse-slice 3D FIB-SEM reconstruction (4x to 8x axial sparsity relative to the native 15 nm slicing pitch), with a dedicated downstream **Signed Distance Field (SDF)** extension for topologically consistent 3D segmentation:
1. **Stage I — Self-Supervised Orthogonal Feature Learning ($E_\phi$):** Pre-trains a shared convolutional encoder and Siamese cross-patch predictor directly on orthogonal $XZ/YZ$ cross-sections via stop-gradient cosine similarity loss without manual labels.
2. **Stage II (Primary) — Sparse-Slice 3D Micrograph Reconstruction ($f_{\theta_{\mathrm{img}}}$):** Decodes continuous 3D electron-scattering intensities directly along orthogonal $XZ/YZ$ planes and fuses dual-plane predictions without relying on lateral-to-axial isotropy assumptions, enabling high-fidelity 4x/8x reconstruction and zero-shot transfer across unseen material systems.
3. **Stage II (Downstream) — Continuous 3D SDF Segmentation ($f_{\theta_{\mathrm{sdf}}}$):** Extends the orthogonal representation to regress a continuous Euclidean signed distance field $\hat{S}(\mathbf{x})$, suppressing "pore-back" (shine-through) artifacts via zero-level-set thresholding ($\hat{S}(\mathbf{x}) \le 0$) while preserving porosity ($\phi$), specific surface area (SSA), and continuous pore size distribution (PSD).

---

## Repository Structure

```text
├── configs/                                             # YAML configs for Stage I, Stage II training, and XZ/YZ inference
│   ├── degradation_physical.yaml                        # Stage I self-supervised orthogonal feature learning
│   ├── train_INR-rdn-liif-volume-sdf-recon.yaml         # Stage II primary SEM reconstruction training (4x)
│   ├── train_INR-rdn-liif-volume-sdf-recon-8.yaml       # Stage II primary SEM reconstruction training (8x)
│   ├── train_INR-rdn-liif-volume-sdf-1.yaml             # Stage II downstream SDF segmentation training (1x)
│   ├── train_INR-rdn-liif-volume-sdf.yaml               # Stage II downstream SDF segmentation training (4x)
│   ├── test_xz.yaml / test_yz.yaml                      # 4x sparse-slice reconstruction inference (XZ / YZ planes)
│   ├── test_xz-8.yaml / test_yz-8.yaml                  # 8x sparse-slice reconstruction inference (XZ / YZ planes)
│   ├── test_xz-split-1.yaml / test_yz-split-1.yaml      # 1x downstream SDF segmentation inference (XZ / YZ planes)
│   └── test_xz-split.yaml / test_yz-split.yaml          # 4x downstream SDF segmentation inference (XZ / YZ planes)
├── datasets/                                            # Dataset loaders, orthogonal slicing, and axial degradation
│   ├── datasets.py, image_folder.py, wrappers.py, degrade.py, queue.py
├── models/                                              # Network architectures
│   ├── simsiam.py                                       # Stage I Siamese self-supervised encoder (E_phi, P_psi)
│   ├── rdn.py, liif.py, mlp.py                          # Orthogonal feature backbone & coordinate-conditioned INR decoders
│   └── controller.py, models.py                         # Model registry and training controller
├── train_stage1_ortho.py                                # Stage I self-supervised orthogonal pre-training
├── train_INR_recon.py                                   # Stage II primary SEM micrograph reconstruction training (4x / 8x)
├── train_INR_sdf.py                                     # Stage II downstream continuous 3D SDF training (1x / 4x)
├── test.py / test-sdf.py                                # Orthogonal plane (XZ / YZ) inference scripts
├── mean.py / mean_sdf.py                                # Dual-plane (XZ + YZ) volume fusion & zero-level-set mask extraction
├── train.sh / test.sh                                   # Shell scripts with full training and inference commands
├── utils.py / show_utils.py                             # Common utilities and visualization helpers
├── requirements.txt                                     # Python dependencies
└── LICENSE                                              # MIT License
```

---

## Environment Installation

### Tested Environment
All training, inference, and quantitative evaluations in this study were conducted in the following environment:
* **OS:** Linux (Ubuntu 22.04)
* **GPU:** NVIDIA H100 (80 GB)
* **Python / Framework:** Python 3.10, PyTorch 2.5.1 (CUDA 12.1)

*(Note: Minimum hardware requirements have not been systematically benchmarked. Because Stage II performs coordinate-wise querying, inference can be run in chunks on GPUs with smaller memory footprints.)*

### Conda Setup
This codebase is built upon the environment configuration of [vEMINR](https://doi.org/10.1002/advs.202511922), with additional dependencies for perceptual metrics (`lpips`, `piq`) and 3D porous media quantification (`porespy`, `scikit-image`).

```bash
# 1. Clone the repository
git clone [https://github.com/Morikunn/Orthogonal-INR-for-sparse-slice-FIB-SEM-reconstruction.git](https://github.com/Morikunn/Orthogonal-INR-for-sparse-slice-FIB-SEM-reconstruction.git)
cd Orthogonal-INR-for-sparse-slice-FIB-SEM-reconstruction

# 2. Create and activate a fresh Conda environment
conda create -n ortho_inr python=3.10 -y
conda activate ortho_inr

# 3. Install PyTorch with CUDA 12.1 (adjust cu121 according to your CUDA driver)
pip install torch==2.5.1 torchvision==0.20.1 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# 4. Install remaining dependencies
pip install -r requirements.txt
```

---

## Dataset Preparation

* **Porous BCFZY Ceramic Electrodes (Generated in this study):** Four $\mathrm{BaCo_{0.4}Fe_{0.4}Zr_{0.1}Y_{0.1}O_{3-\delta}}$ (BCFZY) electrodes ball-milled for `15 min`, `30 min`, `1.5 h`, and `2 h`, imaged via 3D FIB-SEM at a native physical voxel spacing of **10 x 10 x 15 nm³** ($X \times Y \times Z$). Available on Zenodo: [`https://doi.org/10.5281/zenodo.25229043`](https://doi.org/10.5281/zenodo.25229043). (Coming soon)
  * *Micrograph Reconstruction Split:* `15 min`, `1.5 h`, and `2 h` stacks for training; held-out `30 min` stack for unseen evaluation (4x = 60 nm, 8x = 120 nm axial intervals).
  * *Downstream SDF Segmentation Split:* `15 min`, `1.5 h`, and `2 h` annotated stacks partitioned into spatially isolated contiguous axial blocks (`80%` training / `20%` testing) at 1x and 4x scales. Anisotropic 3D Euclidean distance transforms (`spacing = (15, 10, 10) nm`) are computed independently within each split sub-volume to prevent boundary leakage across the split plane, with normalized targets $S_{\mathrm{gt}}(\mathbf{x}) \in [-1, 1]$ ($S_{\mathrm{gt}} < 0$ inside pores, $S_{\mathrm{gt}} > 0$ inside solid).
* **Out-of-Distribution (OOD) Cross-Material Volumes (Zero-Shot Evaluation):** Polymeric filtration membrane, polymeric lithium-ion battery separator, and multi-phase composite battery electrode evaluated at 4x axial sparsity without fine-tuning.

Before running training or inference, update the input volume paths in the corresponding `configs/*.yaml` files to point to your local dataset directory.

---

## Pre-trained Models

Pre-trained model checkpoints are available under [**GitHub Releases (`v1.0.1`)**](https://github.com/Morikunn/Orthogonal-INR-for-sparse-slice-FIB-SEM-reconstruction/releases) *(or update tag name to match your release)*. Download and extract them into the `checkpoint/` directory so the layout matches below:

```text
checkpoint/
├── degrade_z/                 # Stage I self-supervised orthogonal encoder (E_phi)
├── INR-z-/                    # Stage II SEM Image INR (4x reconstruction, epoch-last.pth)
├── INR-z-8/                   # Stage II SEM Image INR (8x reconstruction, epoch-last.pth)
├── INR-sdf-split-1-300/       # Stage II Geometry SDF-INR (1x segmentation, epoch-last.pth)
└── INR-sdf-split-4-300/       # Stage II Geometry SDF-INR (4x segmentation, epoch-last.pth)
```

| Checkpoint Folder | Stage / Task | Axial Scale | Notes |
| :--- | :--- | :--- | :--- |
| `checkpoint/degrade_z` | Stage I Feature Extractor ($E_\phi$) | Orthogonal $XZ/YZ$ | Shared self-supervised feature backbone |
| `checkpoint/INR-z-` | Stage II Primary Reconstruction ($f_{\theta_{\mathrm{img}}}$) | 4x (60 nm) | Evaluated on unseen 30 min BCFZY & zero-shot OOD materials |
| `checkpoint/INR-z-8` | Stage II Primary Reconstruction ($f_{\theta_{\mathrm{img}}}$) | 8x (120 nm) | High-sparsity 3D micrograph reconstruction |
| `checkpoint/INR-sdf-split-1-300` | Stage II Downstream SDF ($f_{\theta_{\mathrm{sdf}}}$) | 1x (15 nm) | Full-resolution continuous 3D SDF segmentation *(specify specimen, e.g., 2 h BCFZY)* |
| `checkpoint/INR-sdf-split-4-300` | Stage II Downstream SDF ($f_{\theta_{\mathrm{sdf}}}$) | 4x (60 nm) | Sparse-slice continuous 3D SDF segmentation *(specify specimen, e.g., 2 h BCFZY)* |

---

## Usage

### 1. Training
All training commands are provided in `train.sh`. Run each stage sequentially (or execute `bash train.sh` after updating dataset paths in `configs/*.yaml`):

```bash
# Stage I: Self-supervised orthogonal feature pre-training
python train_stage1_ortho.py \
    --config configs/degradation_physical.yaml \
    --savedir checkpoint/degrade_z

# Stage II (Primary): Sparse-slice 3D SEM micrograph reconstruction (4x & 8x)
python train_INR_recon.py \
    --config configs/train_INR-rdn-liif-volume-sdf-recon.yaml \
    --savedir checkpoint/INR-z-

python train_INR_recon.py \
    --config configs/train_INR-rdn-liif-volume-sdf-recon-8.yaml \
    --savedir checkpoint/INR-z-8

# Stage II (Downstream): Continuous 3D SDF segmentation (1x & 4x)
python train_INR_sdf.py \
    --config configs/train_INR-rdn-liif-volume-sdf-1.yaml \
    --savedir checkpoint/INR-sdf-split-1-300

python train_INR_sdf.py \
    --config configs/train_INR-rdn-liif-volume-sdf.yaml \
    --savedir checkpoint/INR-sdf-split-4-300
```

### 2. Inference & Dual-Plane ($XZ + YZ$) Fusion
Inference is performed along both orthogonal $XZ$ and $YZ$ planes and then fused into the final 3D volume (see `test.sh` for ready-to-run templates).

**A. Sparse-Slice 3D Micrograph Reconstruction (e.g., 4x on unseen 30 min BCFZY or OOD materials):**
```bash
OUTPUT_DIR="checkpoint/results-30min-z"
mkdir -p $OUTPUT_DIR

python test.py --model_weight checkpoint/INR-z-/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_xz.yaml
python test.py --model_weight checkpoint/INR-z-/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_yz.yaml

# Fuse orthogonal XZ and YZ predictions into the final 3D SEM stack
python mean.py --yz $OUTPUT_DIR/yz.tif --xz $OUTPUT_DIR/xz.tif --save$OUTPUT_DIR/final_reconstructed_30min.tif
```
*(For 8x reconstruction, use `checkpoint/INR-z-8/epoch-last.pth` with `configs/test_xz-8.yaml` and `configs/test_yz-8.yaml`.)*

**B. Downstream Continuous 3D SDF Segmentation & Zero-Level-Set Mask Extraction (e.g., 4x sparsity):**
```bash
OUTPUT_DIR="checkpoint/results-2h-INR-sdf-split-4-300"
mkdir -p $OUTPUT_DIR

python test-sdf.py --model_weight checkpoint/INR-sdf-split-4-300/epoch-300.pth --save $OUTPUT_DIR --test_config configs/test_xz-split.yaml --save_mask --save_sdf
python test-sdf.py --model_weight checkpoint/INR-sdf-split-4-300/epoch-300.pth --save $OUTPUT_DIR --test_config configs/test_yz-split.yaml --save_mask --save_sdf

# Fuse orthogonal SDF fields and extract the binary mask at the zero-level set (SDF <= 0)
python mean_sdf.py \
    --yz $OUTPUT_DIR/yz_sdf_field.tif \
    --xz $OUTPUT_DIR/xz_sdf_field.tif \
    --save_sdf $OUTPUT_DIR/fused_sdf_2h.tif \
    --save_mask $OUTPUT_DIR/fused_mask_2h.tif
```
*(For 1x full-resolution segmentation, replace the checkpoint and configs with `checkpoint/INR-sdf-split-1-300/epoch-300.pth` and `configs/test_xz-split-1.yaml` / `configs/test_yz-split-1.yaml`.)*

### 3. Quantitative Evaluation Note
* **Micrograph Reconstruction:** Slice-wise PSNR, MAE, FSIM (`piq.fsim`), and LPIPS (`lpips.LPIPS(net='vgg')`) are computed on normalized `[0, 1]` slices.
* **Downstream Segmentation & 3D Porous Media Descriptors:** Slice-wise Precision, Recall, and IoU are computed on the zero-level-set binary masks (`fused_mask_*.tif`). For strictly unbiased comparison with discrete 2D baselines, macroscopic porosity ($\phi$), specific surface area (SSA via anisotropic Marching Cubes in `skimage.measure.marching_cubes` at `level=0.5`, physical spacing `10 x 10 x 15 nm³`), and continuous 3D pore size distribution (PSD via `porespy.filters.local_thickness`) are computed uniformly from discretized binary voxel masks.

---

## Citation

If you find this code, pre-trained weights, or dataset useful in your research, please cite our paper:

```bibtex
@article{yu2026orthogonal,
  title   = {Orthogonal implicit neural representation for sparse-slice 3D FIB-SEM reconstruction with SDF-based segmentation},
  author  = {Yu, Senhao and Fei, Ben and Chen, Yan and Zhou, Chuan and Yu, Yixiao and Sun, Baoli and Shao, Xiaohong and Ouyang, Wanli and Wang, Zhihui},
  journal = {npj Computational Materials},
  year    = {2026},
  note    = {Under Review}
}
```

---

## Acknowledgements

This codebase builds upon [vEMINR](https://doi.org/10.1002/advs.202511922), [LIIF](https://github.com/yinboc/liif), [SimSiam](https://github.com/facebookresearch/simsiam), and [PoreSpy](https://github.com/PMEAL/porespy). We thank the authors for making their codebases publicly available.

## License

This project is released under the [MIT License](LICENSE).
