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
import matplotlib.pyplot as plt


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
	parser.add_argument('--save_sdf', action='store_true', help='If True, also save the predicted segmentation mask volume.')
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
			pred_sdf = pred[..., 1:2].detach().cpu()
			pred = pred[..., 0:1]


		pred = pred * 0.5 + 0.5
		pred = pred.detach().view(-1, h, w).cpu()  # [batch, h, w]
		# show_imgs(pred.unsqueeze(1))
		pred = pred.numpy()

		# --- 新增的保存单张 Mask 和 SDF 可视化 PNG 的逻辑 ---
		if args.save_mask and pred_sdf is not None:
			pred_sdf = pred_sdf.numpy()
			mask_dir = f'{args.save}/{direct}_mask'
			sdf_vis_dir = f'{args.save}/{direct}_sdf_vis' # ✨ 新增 SDF 伪彩图目录
			os.makedirs(mask_dir, exist_ok=True)
			os.makedirs(sdf_vis_dir, exist_ok=True)

		for i in range(pred.shape[0]):
			img_array = np.clip(pred[i] * 65535, 0, 65535).astype(np.uint16)
			io.imsave(f'{args.save}/{direct}/{idx}.png', img_array)

			# --- 关键修复：统一在这里只初始化一次 3D 矩阵！ ---
			if volume is None:
				if direct == 'yz':
					volume = np.zeros((h, w, length), dtype=np.uint16)
					if args.save_mask:
						mask_volume = np.zeros((h, w, length), dtype=np.uint8) # Mask 初始化放在这里
						sdf_volume = np.zeros((h, w, length), dtype=np.float32) # ✨ 新增 3D SDF 体积缓存
				else:
					volume = np.zeros((h, length, w), dtype=np.uint16)
					if args.save_mask:
						mask_volume = np.zeros((h, length, w), dtype=np.uint8) # Mask 初始化放在这里
						sdf_volume = np.zeros((h, length, w), dtype=np.float32) # ✨ 新增 3D SDF 体积缓存

			# 赋值灰度图切片
			if direct == 'yz':
				volume[:, :, idx] = img_array.reshape(h, w)
			else:
				volume[:, idx, :] = img_array.reshape(h, w)
			
			if args.save_mask and pred_sdf is not None:
				# ✨ 获取当前预测的连续 SDF 场 (此时包含了正负数)
				current_sdf = pred_sdf[i].reshape(h, w)
				
				# 🚨 终极物理法则：SDF 大于 0 的地方就是孔隙！无需纠结任何人工阈值
				mask_array = ((current_sdf > 0).astype(np.uint8) * 255)
				io.imsave(f'{mask_dir}/{idx}.png', mask_array)
				
				# ==========================================
				# ✨ SDF 伪彩色可视化 (红白蓝发散映射)
				# ==========================================
				# 动态计算当前切片的极值，确保白色严格对齐 0 (即物理边界)
				limit = np.max(np.abs(current_sdf)) + 1e-5
				norm = plt.Normalize(vmin=-limit, vmax=limit)
				# 使用 RdBu_r: 红色代表 >0 (孔隙深处), 蓝色代表 <0 (材料腹地), 白色代表 =0 (固液界面)
				cmap = plt.get_cmap('RdBu_r') 
				
				sdf_color = cmap(norm(current_sdf))
				sdf_color_uint8 = (sdf_color[:, :, :3] * 255).astype(np.uint8)
				io.imsave(f'{sdf_vis_dir}/{idx}.png', sdf_color_uint8)
				
				# 删除原本写在这里的 np.zeros_like，直接向全局的 mask_volume 中赋值即可！
				if direct == 'yz':
					mask_volume[:, :, idx] = (mask_array > 127).reshape(h, w)
					sdf_volume[:, :, idx] = current_sdf
				else:
					mask_volume[:, idx, :] = (mask_array > 127).reshape(h, w)
					sdf_volume[:, idx, :] = current_sdf

			idx += 1


		
			


	if direct == 'yz':
		volume = volume[:, :, :idx]
	else:
		volume = volume[:, :idx, :]
	io.imsave(f'{args.save}/{direct}.tif', volume)

	if args.save_mask and pred_sdf is not None:
		if direct == 'yz':
			mask_volume = mask_volume[:, :, :idx]
			sdf_volume = sdf_volume[:, :, :idx]
		else:
			mask_volume = mask_volume[:, :idx, :]
			sdf_volume = sdf_volume[:, :idx, :]
		io.imsave(f'{args.save}/{direct}_mask.tif', mask_volume)
		# ✨ 这是一份极具科学价值的数据：直接保存包含了亚像素界面的 3D 浮点几何场！
		io.imsave(f'{args.save}/{direct}_sdf_field.tif', sdf_volume) 

	visualize_orthogonal_views(volume)


	if args.save_mask and pred_sdf is not None:
		visualize_orthogonal_views(mask_volume)










