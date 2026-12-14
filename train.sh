#!/bin/bash

# Stage I: Self-supervised orthogonal (XZ/YZ) feature pre-training
python train_stage1_ortho.py --config configs/degradation_physical.yaml --savedir checkpoint/degrade_z

# Stage II (Primary): Sparse-slice 3D SEM micrograph reconstruction (4x and 8x)
python train_INR_recon.py --config configs/train_INR-rdn-liif-volume-recon.yaml --savedir checkpoint/INR-z-
python train_INR_recon.py --config configs/train_INR-rdn-liif-volume-recon-8.yaml --savedir checkpoint/INR-z-8

# Stage II (Downstream): Continuous 3D SDF segmentation (1x and 4x)
python train_INR_sdf.py --config configs/train_INR-rdn-liif-volume-sdf-1.yaml --savedir checkpoint/INR-sdf-split-1-300
python train_INR_sdf.py --config configs/train_INR-rdn-liif-volume-sdf.yaml --savedir checkpoint/INR-sdf-split-4-300
