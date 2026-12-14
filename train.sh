python train_degrade-sdf.py --config configs/degradation_physical.yaml  --savedir checkpoint/degrade_z
python train_INR_sdf-synthetic.py --config configs/train_INR-rdn-liif-volume-sdf-synthetic.yaml --savedir checkpoint/INR-z-
python train_INR_sdf-synthetic.py --config configs/train_INR-rdn-liif-volume-sdf-synthetic-8.yaml --savedir checkpoint/INR-z-8

python train_INR_sdf.py --config configs/train_INR-rdn-liif-volume-sdf-1.yaml --savedir checkpoint/INR-sdf-split-1-300
python train_INR_sdf.py --config configs/train_INR-rdn-liif-volume-sdf.yaml --savedir checkpoint/INR-sdf-split-4-300





