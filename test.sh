#!/bin/bash

#OUTPUT_DIR="checkpoint/results-30min-z"
OUTPUT_DIR="checkpoint/results-2h-INR-sdf-split-4-300"

mkdir -p $OUTPUT_DIR

#python test.py --model_weight checkpoint/INR-z-/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_xz.yaml
#python test.py --model_weight checkpoint/INR-z-/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_yz.yaml

#python test-sdf.py --model_weight checkpoint/INR-z-8/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_xz-8.yaml
#python test-sdf.py --model_weight checkpoint/INR-z-8/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_yz-8.yaml

python test-sdf.py --model_weight checkpoint/INR-sdf-split-4-300/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_xz-split.yaml --save_mask --save_sdf
python test-sdf.py --model_weight checkpoint/INR-sdf-split-4-300/epoch-last.pth --save $OUTPUT_DIR --test_config configs/test_yz-split.yaml --save_mask --save_sdf

#python mean.py --yz $OUTPUT_DIR/yz.tif --xz $OUTPUT_DIR/xz.tif --save $OUTPUT_DIR/final_reconstructed_30min.tif
python mean_sdf.py --yz $OUTPUT_DIR/yz_sdf_field.tif --xz $OUTPUT_DIR/xz_sdf_field.tif --save_sdf $OUTPUT_DIR/fused_sdf_2h.tif --save_mask $OUTPUT_DIR/fused_mask_2h.tif

