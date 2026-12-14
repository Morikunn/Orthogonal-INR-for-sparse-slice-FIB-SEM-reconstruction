import argparse
import os.path

import yaml
from PIL import Image
from tqdm import tqdm
import numpy as np
import datasets
import models
import utils
from models.controller import *
import torch
from skimage import io
from show_utils import show_imgs, visualize_orthogonal_views
import torch.nn.functional as F


def batched_predict(model, inp, coord, cell, bsize):
	n = coord.shape[1]
	ql = 0
	preds = []

	feature = model.encoder(inp) # fix
	model.SR.gen_feat(inp)

	while ql < n:
		qr = min(ql + bsize, n)
		pred = model.SR.query_rgb(coord[:, ql: qr, :], cell[:, ql: qr, :], feature)
		preds.append(pred)
		ql = qr
	pred = torch.cat(preds, dim=1)
	return pred

def batched_predict_edge(model, inp, coord, cell, bsize):
    n = coord.shape[1]
    ql = 0
    preds = []

    # --- ✨ 核心修改：测试阶段的双通道分流 ✨ ---
    inp_gray = inp[:, 0:1, :, :]  # 取出通道0 (灰度)
    
    # 灰度图过 SimSiam
    feature = model.encoder(inp_gray) 
    
    # 双通道图过 RDN
    model.SR.gen_feat(inp)

    while ql < n:
        qr = min(ql + bsize, n)
        pred = model.SR.query_rgb(coord[:, ql: qr, :], cell[:, ql: qr, :], feature)
        preds.append(pred)
        ql = qr
    pred = torch.cat(preds, dim=1)
    return pred

# def batched_predict(model, inp, coord, cell, bsize):
#     n = coord.shape[1]
#     ql = 0
#     preds = []

#     # 1. 提取全局退化表征 (保持原样，千万不要 Padding，它输出的是 2D 向量)
#     feature = model.encoder(inp) 

#     # --- ✨ 核心修复：针对内部 RDN 特征图的无痕填充 ✨ ---
#     pad = 16
#     # 对输入图像进行镜像扩充
#     inp_padded = F.pad(inp, (pad, pad, pad, pad), mode='reflect')
    
#     # 让 SR 模块 (RDN) 提取带有物理边界上下文的特征图
#     # 提取后的 4D 特征图会自动保存在 model.SR.feat 中
#     model.SR.gen_feat(inp_padded)
    
#     # 强行截断内部的特征图，将其完美对齐回原始的 coord 坐标系！
#     model.SR.feat = model.SR.feat[:, :, pad:-pad, pad:-pad]
#     # -----------------------------------------------------------

#     while ql < n:
#         qr = min(ql + bsize, n)
#         pred = model.SR.query_rgb(coord[:, ql: qr, :], cell[:, ql: qr, :], feature)
#         preds.append(pred)
#         ql = qr
#     pred = torch.cat(preds, dim=1)
#     return pred


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--model_weight', help='your path to model_weight.pth', default='checkpoints/sr/EPFL/epoch-best.pth')
	parser.add_argument('--save', help='your path to save reconstructed image', default='output')
	parser.add_argument('--test_config', help='test config file path', default='configs/test_yz.yaml')
	parser.add_argument('--save_mask', action='store_true', help='If True, also save the predicted segmentation mask volume.')
	args = parser.parse_args()

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	with open(args.test_config, 'r') as f:
		config = yaml.load(f, Loader=yaml.FullLoader)

	direct = config['test_dataset']['dataset']['args']['direction']
	scale = config['test_dataset']['dataset']['args']['scale']

	save_dir = os.path.join(args.save, direct)
	if not os.path.exists(save_dir):
		os.mkdir(save_dir)

	loader = datasets.make_data_loaders(config, DDP=False, state='test')

	if direct not in ['xz', 'yz']:
		raise ValueError('direction should be xz or yz')


	model = models.make(config['model'], args={'config': config}, load_sd=args.model_weight).to(device)


	bs = config['batch_size']
	length = len(loader) * bs

	volume = None
	idx = 0

	for batch in tqdm(loader, leave=False, desc='test'):
		inp, coord, cell, shape = batch['inp'], batch['coord'], batch['cell'], batch['shape']
		inp, coord, cell = inp.to(device), coord.to(device), cell.to(device)

		# show_imgs(inp.cpu())
		inp = (inp - 0.5) / 0.5
		h = shape[0][0]
		w = shape[1][0]
		model.eval()
		with torch.no_grad():
			pred = batched_predict(model, inp, coord, cell, bsize=30000)
		
		# --- 新增的双通道切分逻辑 ---
		pred_mask = None
		if pred.shape[-1] == 2:
			#pred_img = pred[..., 0:1]
			pred_mask = torch.sigmoid(pred[..., 1:2]).detach().cpu() # 激活概率
			#pred_mask = torch.relu(pred[..., 1:2]).detach().cpu()
			pred = pred[..., 0:1]

			


		pred = pred * 0.5 + 0.5
		pred = pred.detach().view(-1, h, w).cpu()  # [batch, h, w]
		# show_imgs(pred.unsqueeze(1))
		pred = pred.numpy()

		# --- 新增的保存单张 Mask PNG 的逻辑 ---
		if args.save_mask and pred_mask is not None:

			pred_mask = pred_mask.numpy()
			mask_dir = f'{args.save}/{direct}_mask'
			os.makedirs(mask_dir, exist_ok=True)

		for i in range(pred.shape[0]):
			img_array = np.clip(pred[i] * 65535, 0, 65535).astype(np.uint16)
			io.imsave(f'{args.save}/{direct}/{idx}.png', img_array)

			# --- 关键修复：统一在这里只初始化一次 3D 矩阵！ ---
			if volume is None:
				if direct == 'yz':
					volume = np.zeros((h, w, length), dtype=np.uint16)
					if args.save_mask:
						mask_volume = np.zeros((h, w, length), dtype=np.uint8) # Mask 初始化放在这里
				else:
					volume = np.zeros((h, length, w), dtype=np.uint16)
					if args.save_mask:
						mask_volume = np.zeros((h, length, w), dtype=np.uint8) # Mask 初始化放在这里

			# 赋值灰度图切片
			if direct == 'yz':
				volume[:, :, idx] = img_array.reshape(h, w)
			else:
				volume[:, idx, :] = img_array.reshape(h, w)
			
			if args.save_mask and pred_mask is not None:
				# 将概率 > 0.5 的判定为孔隙 (1)，否则为 0。为了可视化保存为 255
				mask_array = ((pred_mask[i] > 0.5).astype(np.uint8) * 255).reshape(img_array.shape)
				#mask_array = ((pred_mask[i] > 0.4).astype(np.uint8) * 255).reshape(img_array.shape)
				#mask_array = ((pred_mask[i] > 0.005).astype(np.uint8) * 255).reshape(img_array.shape)

				# # 1. 显式引入与训练时完全一致的物理渲染衰减系数
				# alpha_prob = 5 * 100

				# # 2. 将网络预测的物理深度 (Depth)，渲染为孔隙存在的物理概率 (Probability)
				# # 注意：此时的 pred_mask 变量里装的是深度值
				# prob_array = 1.0 - np.exp(-alpha_prob * pred_mask[i])

				# # 3. 使用极其标准、毫无争议的 0.5 (50% 概率) 作为硬截断阈值！
				# mask_array = ((prob_array > 0.5).astype(np.uint8) * 255).reshape(img_array.shape)
				

				io.imsave(f'{mask_dir}/{idx}.png', mask_array)
				
				# 删除原本写在这里的 np.zeros_like，直接向全局的 mask_volume 中赋值即可！
				if direct == 'yz':
					mask_volume[:, :, idx] = (mask_array > 127).reshape(h, w)
				else:
					mask_volume[:, idx, :] = (mask_array > 127).reshape(h, w)

			idx += 1


		
			


	if direct == 'yz':
		volume = volume[:, :, :idx]
	else:
		volume = volume[:, :idx, :]
	io.imsave(f'{args.save}/{direct}.tif', volume)

	if args.save_mask and pred_mask is not None:
		if direct == 'yz':
			mask_volume = mask_volume[:, :, :idx]
		else:
			mask_volume = mask_volume[:, :idx, :]
		io.imsave(f'{args.save}/{direct}_mask.tif', mask_volume)

	visualize_orthogonal_views(volume)


	if args.save_mask and pred_mask is not None:
		visualize_orthogonal_views(mask_volume)










