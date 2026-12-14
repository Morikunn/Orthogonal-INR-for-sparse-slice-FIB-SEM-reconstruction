import functools
import random
import math
from PIL import Image
import pdb
import numpy as np

import torch
from torch.utils.data import Dataset

from datasets import register
from utils import to_pixel_samples, make_coord
import torch.nn.functional as F

def to_pixel_samples_phased(img_crop, scale, phase=0):
    """
    专门为 FIB-SEM 物理断层设计的坐标对齐生成器。
    假设 img_crop 的 shape 为 [C, H_hr, W_hr]，其中 H 是 Z 轴 (各向异性轴)
    """
    C, H_hr, W_hr = img_crop.shape
    H_lr = H_hr // scale

    # 1. W 轴 (各向同性轴，X/Y轴): 物理上是连续密集的，直接使用标准中心对齐网格
    w_coords = -1 + (2 * torch.arange(W_hr).float() + 1) / W_hr

    # 2. H 轴 (各向异性轴，Z轴): 强制对齐到 LR 的物理相位
    # 提取 LR 的第一个像素在标准 [-1, 1] 空间下的锚点坐标
    lr_h_0 = -1 + 1 / H_lr
    
    # 定义 HR 切片在连续坐标系中的真实物理步长
    step_h = 2.0 / H_hr
    
    # ✨ 核心对齐公式：
    # 当 j == phase 时，h_coords[j] 绝对等于 lr_h_0
    h_coords = lr_h_0 + (torch.arange(H_hr).float() - phase) * step_h

    # 3. 组合为最终的 2D 网格坐标
    grid_h, grid_w = torch.meshgrid(h_coords, w_coords, indexing='ij')
    
    # 展平为 INR 需要的 (N, 2) 形状，并提取对应的 RGB 值
    coord = torch.stack([grid_h, grid_w], dim=-1).view(-1, 2)
    rgb = img_crop.contiguous().view(C, -1).t()
    
    return coord, rgb

# ==========================================
# 1. for supervised learning with pair data
# ==========================================
@register('sr-implicit-paired')
class SRImplicitPaired(Dataset):

    def __init__(self, dataset, inp_size=None, augment=False, sample_q=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        # 兼容字典和元组格式
        if isinstance(dataset_out, dict):
            img_lr = dataset_out.get('img_lr', dataset_out.get('img'))
            img_hr = dataset_out.get('img_hr', dataset_out.get('img'))
            mask_hr = dataset_out.get('mask', None)
        else:
            img_lr, img_hr = dataset_out
            mask_hr = None

        s = img_hr.shape[-2] / img_lr.shape[-2]  # assume int scale
        
        if self.inp_size is None:
            h_hr, w_hr = img_hr.shape[-2:]
            h_lr, w_lr = img_lr.shape[-2:]
            crop_lr, crop_hr = img_lr, img_hr
            crop_mask = mask_hr
        else:
            w_lr = self.inp_size
            x0 = random.randint(0, img_lr.shape[-2] - w_lr)
            y0 = random.randint(0, img_lr.shape[-1] - w_lr)
            crop_lr = img_lr[:, x0: x0 + w_lr, y0: y0 + w_lr]
            
            w_hr = round(w_lr * s)
            x1 = round(x0 * s)
            y1 = round(y0 * s)
            crop_hr = img_hr[:, x1: x1 + w_hr, y1: y1 + w_hr]
            
            if mask_hr is not None:
                crop_mask = mask_hr[:, x1: x1 + w_hr, y1: y1 + w_hr]
            else:
                crop_mask = None

        # --- 🚨 严格同步的数据增强 ---
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            crop_lr = augment_fn(crop_lr)
            crop_hr = augment_fn(crop_hr)
            if crop_mask is not None:
                crop_mask = augment_fn(crop_mask)

        shape = torch.tensor(crop_hr.shape)
        hr_coord, hr_rgb = to_pixel_samples(crop_hr.contiguous())

        ret = {
            'inp': crop_lr,
            'coord': hr_coord,
            'gt': hr_rgb,
            'shape': shape
        }

        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            ret['coord'] = hr_coord
            ret['gt'] = hr_rgb
            
            if crop_mask is not None:
                hr_mask_samples = to_pixel_samples(crop_mask.contiguous())[1]
                hr_mask_samples = hr_mask_samples[sample_lst]
                ret['gt_mask'] = hr_mask_samples

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]
        ret['cell'] = cell

        return ret


# ==========================================
# 2. for degradation model (SimSiam 提取器)
# ==========================================
@register('sr-degrade')
class ScaleDownsampled_degrade(Dataset):

    def __init__(self, dataset, inp_size=48, augment=False, scale=1):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.scale = scale



    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, s = idx
        if self.scale:
            s = self.scale
        img = self.dataset[idx]


        h_lr = self.inp_size
        w_lr = round(h_lr * s)
        try:
            x0 = random.randint(0, img.shape[-2] - h_lr)
            y0 = random.randint(0, img.shape[-1] - w_lr)
            x1 = random.randint(0, img.shape[-2] - h_lr)
            y1 = random.randint(0, img.shape[-1] - w_lr)

            # clean
            crop_q = img[:, x0: x0 + h_lr, y0: y0 + w_lr]
            crop_k = img[:, x1: x1 + h_lr, y1: y1 + w_lr]
        except:
            pdb.set_trace()


        return {
            'query': crop_q,
            'key': crop_k,
        }


@register('physical-degrade')
class PhysicalDegradeWrapper(Dataset):
    """
    专门为 FIB-SEM 物理断层设计的预训练 Wrapper。
    从同一张真实的 LR 侧面图中，提取两个随机裁剪的 Patch (Query 和 Key)。
    强制 SimSiam 学习提取跨越材料纹理的 "物理断层伪影" 表征。
    """
    def __init__(self, dataset, inp_size=48, augment=True, **kwargs):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        # 兼容字典和张量格式
        img = dataset_out['img'] if isinstance(dataset_out, dict) else dataset_out

        def get_random_crop(image):
            _, h, w = image.shape
            
            # 动态镜像填充，防止图片比 crop_size 小
            pad_h = max(0, self.inp_size - h)
            pad_w = max(0, self.inp_size - w)
            if pad_h > 0 or pad_w > 0:
                image = F.pad(image, (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2), mode='reflect')
                _, h, w = image.shape

            # 随机裁剪
            i = random.randint(0, h - self.inp_size)
            j = random.randint(0, w - self.inp_size)
            crop = image[:, i:i+self.inp_size, j:j+self.inp_size]

            # 严格的数据增强 (对于侧面图，不要乱翻转对角线，保留物理 Z 轴属性)
            if self.augment:
                if random.random() < 0.5: crop = crop.flip(-2) # 上下翻转
                if random.random() < 0.5: crop = crop.flip(-1) # 左右翻转
            return crop

        # 生成同一张物理退化图的两个不同视角
        q_patch = get_random_crop(img)
        k_patch = get_random_crop(img)

        return {'query': q_patch, 'key': k_patch}

@register('physical-degrade-3d')
class PhysicalDegrade3DWrapper(Dataset):
    """
    3D FIB-SEM 物理断层预训练 Wrapper。
    从真实的 3D 体数据中提取两个随机的 3D Patch (Query 和 Key)。
    """
    def __init__(self, dataset, crop_z=16, crop_xy=48, augment=True, **kwargs):
        self.dataset = dataset
        self.crop_z = crop_z
        self.crop_xy = crop_xy
        self.augment = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        # img 形状为 (1, Z, Y, X)
        img = dataset_out['img'] if isinstance(dataset_out, dict) else dataset_out

        def get_random_crop_3d(volume):
            c, d, h, w = volume.shape
            
            # 动态镜像填充，防止体数据比 crop_size 小
            pad_d = max(0, self.crop_z - d)
            pad_h = max(0, self.crop_xy - h)
            pad_w = max(0, self.crop_xy - w)
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                # pad 格式: (左右, 上下, 前后)
                volume = F.pad(volume, (pad_w//2, pad_w - pad_w//2, 
                                        pad_h//2, pad_h - pad_h//2, 
                                        pad_d//2, pad_d - pad_d//2), mode='reflect')
                c, d, h, w = volume.shape

            # 3D 随机裁剪
            i_z = random.randint(0, d - self.crop_z)
            i_y = random.randint(0, h - self.crop_xy)
            i_x = random.randint(0, w - self.crop_xy)
            crop = volume[:, i_z:i_z+self.crop_z, i_y:i_y+self.crop_xy, i_x:i_x+self.crop_xy]

            # 🚨 严格的数据增强：仅允许 XY 轴翻转，绝对不要翻转 Z 轴以保留扫描方向的断层特征
            if self.augment:
                if random.random() < 0.5: crop = crop.flip(-2) # Y 轴上下翻转
                if random.random() < 0.5: crop = crop.flip(-1) # X 轴左右翻转

                # 🌟 新增：随机亮度与对比度微调 (Intensity Jitter)
                # 这迫使模型忽略绝对灰度，聚焦物理断层结构
                if random.random() < 0.8:
                    brightness_factor = random.uniform(0.8, 1.2)
                    contrast_factor = random.uniform(0.8, 1.2)
                    
                    # 调整对比度 (均值中心化)
                    mean_val = crop.mean()
                    crop = (crop - mean_val) * contrast_factor + mean_val
                    # 调整亮度
                    crop = crop * brightness_factor
                    
                    # 截断以确保物理意义合法
                    crop = torch.clamp(crop, 0.0, 1.0)
                    
                # 🌟 新增：轻微的高斯噪声 (模拟真实 SEM 散粒噪声的变化)
                if random.random() < 0.5:
                    noise = torch.randn_like(crop) * 0.02
                    crop = torch.clamp(crop + noise, 0.0, 1.0)

            return crop

        # 生成同一张物理退化 3D 体数据的两个不同增强视角
        q_patch = get_random_crop_3d(img)
        k_patch = get_random_crop_3d(img)

        return {'query': q_patch, 'key': k_patch}

# ==========================================
# 3. for SR model / 自监督 / 正交多任务训练
# ==========================================
@register('sr-gaussian')
class ScaleDownsampled_gaussian(Dataset):

    def __init__(self, dataset, inp_size=48, augment=False, sample_q=None, scale=1):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        self.scale = scale

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        # 兼容新旧格式
        if isinstance(dataset_out, dict):
            img = dataset_out['img']
            mask = dataset_out.get('mask', None)
        else:
            img = dataset_out
            mask = None

        # img 是 (1, H, W) 的 tensor
        _, h, w = img.shape
        crop_size = round(self.inp_size * self.scale) # 保证整数尺寸


        # --- ✨ 核心修复：动态镜像填充 (防止 Z 轴尺寸不够被跳过裁剪) ✨ ---
        import torch.nn.functional as F
        
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)

        if pad_h > 0 or pad_w > 0:
            # 计算上下左右分别需要 pad 多少像素
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            
            # 使用反射镜像模式进行填充，保证边缘物理纹理连贯
            img = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            if mask is not None:
                mask = F.pad(mask, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            
            # 更新填充后的新尺寸 (此时 h 和 w 至少等于 crop_size)
            _, h, w = img.shape
        # -------------------------------------------------------------

        # 1. 生成随机裁剪坐标 (现在所有的图像都绝对满足尺寸要求了！)
        i = random.randint(0, h - crop_size)
        j = random.randint(0, w - crop_size)
        
        hr_img_crop = img[:, i:i+crop_size, j:j+crop_size]
        if mask is not None:
            hr_mask_crop = mask[:, i:i+crop_size, j:j+crop_size]

        # ---> 🚨 同步的数据增强逻辑 (保持你之前加好的翻转/旋转代码不变) <--


        # # 1. 生成随机裁剪坐标，并同步裁剪图像和掩码
        # if h > crop_size and w > crop_size:
        #     i = random.randint(0, h - crop_size)
        #     j = random.randint(0, w - crop_size)
        #     hr_img_crop = img[:, i:i+crop_size, j:j+crop_size]
        #     if mask is not None:
        #         hr_mask_crop = mask[:, i:i+crop_size, j:j+crop_size]
        # else:
        #     hr_img_crop = img
        #     if mask is not None:
        #         hr_mask_crop = mask

        # --- 🚨 严格同步的数据增强逻辑 🚨 ---
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            # 同步翻转图像和 Mask
            hr_img_crop = augment_fn(hr_img_crop)
            if mask is not None:
                hr_mask_crop = augment_fn(hr_mask_crop)
        # ----------------------------------------------

        # 2. 转换像素为坐标采样点 (INR 所需格式)
        hr_coord, hr_rgb = to_pixel_samples(hr_img_crop.contiguous())
        
        # 将高清图像块当作网络输入 ('inp')
        ret = {'inp': hr_img_crop}
        
        # 3. 采样坐标点
        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            
            if mask is not None:
                # Mask 也必须转化为对应的采样点序列，并且是对已经增强过的 Mask 采样
                hr_mask_samples = to_pixel_samples(hr_mask_crop.contiguous())[1]
                hr_mask_samples = hr_mask_samples[sample_lst]
                ret['gt_mask'] = hr_mask_samples

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-2]
        cell[:, 1] *= 2 / hr_img_crop.shape[-1]

        ret['coord'] = hr_coord
        ret['cell'] = cell
        ret['gt'] = hr_rgb
        ret['scale'] = self.scale

        return ret

def to_voxel_samples(vol):
    """
    将 3D 体素数据转为 (N, 3) 的连续 3D 坐标和 (N, C) 的特征值。
    生成的坐标范围在 [-1, 1] 之间。
    """
    c, z, y, x = vol.shape
    
    # 构建各个维度的归一化坐标 [-1, 1]
    vz = (torch.arange(z, dtype=torch.float) + 0.5) / z * 2 - 1
    vy = (torch.arange(y, dtype=torch.float) + 0.5) / y * 2 - 1
    vx = (torch.arange(x, dtype=torch.float) + 0.5) / x * 2 - 1

    # PyTorch meshgrid 在 3D 下采用 'ij' 索引生成 (Z, Y, X) 的网格
    # 但为了配合后续 grid_sample，我们组合成 (X, Y, Z) 的坐标点
    grid_z, grid_y, grid_x = torch.meshgrid(vz, vy, vx, indexing='ij')
    
    coord = torch.stack([grid_x, grid_y, grid_z], dim=-1).view(-1, 3)
    val = vol.view(c, -1).t()
    
    return coord, val

@register('sr-paired-volume-3d')
class SRVolumePaired3DWrapper(torch.utils.data.Dataset):
    """
    3D INR 核心预处理模块。
    执行 3D 随机裁剪、各向异性边界填充、3D 坐标网格生成与点云采样。
    """
    def __init__(self, dataset, inp_size=48, scale=4, sample_q=9216, augment=True, **kwargs):
        self.dataset = dataset
        self.inp_size = inp_size    # XY 面的裁剪尺寸
        self.scale = scale          # Z 轴的下采样/重建倍率
        self.sample_q = sample_q    # 每次前向传播采样的 3D 坐标点数
        self.augment = augment

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        img_lr = dataset_out['img_lr'] 
        img_hr = dataset_out['img_hr'] 
        mask_hr = dataset_out['mask_hr']
        
        _, z_lr, y_lr, x_lr = img_lr.shape
        
        # --- ✨ 3D 各向异性裁剪尺寸计算 ✨ ---
        crop_z_lr = self.inp_size // self.scale  # LR 的 Z 轴裁剪深度 (如 48/4 = 12)
        crop_y = self.inp_size                   # Y 轴高度 (保持一致)
        crop_x = self.inp_size                   # X 轴宽度 (保持一致)
        
        crop_z_hr = crop_z_lr * self.scale       # HR 的 Z 轴裁剪深度 (如 12*4 = 48)

        # --- 🛡️ 动态 3D 镜像填充 (防止体数据边缘小于裁剪尺寸) ---
        pad_z_lr = max(0, crop_z_lr - z_lr)
        pad_y = max(0, crop_y - y_lr)
        pad_x = max(0, crop_x - x_lr)

        if pad_z_lr > 0 or pad_y > 0 or pad_x > 0:
            # 3D pad 顺序: (X_left, X_right, Y_top, Y_bottom, Z_front, Z_back)
            pad_tuple_lr = (pad_x//2, pad_x - pad_x//2, 
                            pad_y//2, pad_y - pad_y//2, 
                            pad_z_lr//2, pad_z_lr - pad_z_lr//2)
            img_lr = F.pad(img_lr, pad_tuple_lr, mode='reflect')
            
            # HR 数据在 Z 轴上需要严格乘以物理 scale
            pad_tuple_hr = (pad_x//2, pad_x - pad_x//2, 
                            pad_y//2, pad_y - pad_y//2, 
                            (pad_z_lr//2) * self.scale, (pad_z_lr - pad_z_lr//2) * self.scale)
            
            img_hr = F.pad(img_hr, pad_tuple_hr, mode='reflect')
            mask_hr = F.pad(mask_hr, pad_tuple_hr, mode='reflect')
            
            _, z_lr, y_lr, x_lr = img_lr.shape

        # --- 🎲 随机生成 3D 裁剪起始点 ---
        i_z_lr = random.randint(0, z_lr - crop_z_lr)
        i_y = random.randint(0, y_lr - crop_y)
        i_x = random.randint(0, x_lr - crop_x)
        
        # 映射 HR 在 Z 轴的起始点
        i_z_hr = i_z_lr * self.scale
        
        lr_crop = img_lr[:, i_z_lr:i_z_lr+crop_z_lr, i_y:i_y+crop_y, i_x:i_x+crop_x]
        hr_img_crop = img_hr[:, i_z_hr:i_z_hr+crop_z_hr, i_y:i_y+crop_y, i_x:i_x+crop_x]
        hr_mask_crop = mask_hr[:, i_z_hr:i_z_hr+crop_z_hr, i_y:i_y+crop_y, i_x:i_x+crop_x]

        # --- 🚨 严格 3D 数据增强 🚨 ---
        if self.augment:
            # FIB-SEM 的各向异性退化不允许 Z 轴翻转，仅保留 X 和 Y 轴
            if random.random() < 0.5:
                lr_crop = lr_crop.flip(-2)       # Y 轴翻转
                hr_img_crop = hr_img_crop.flip(-2)
                hr_mask_crop = hr_mask_crop.flip(-2)
            if random.random() < 0.5:
                lr_crop = lr_crop.flip(-1)       # X 轴翻转
                hr_img_crop = hr_img_crop.flip(-1)
                hr_mask_crop = hr_mask_crop.flip(-1)

        # --- 🌐 转换体素为 3D 坐标空间采样点 ---
        hr_coord, hr_rgb = to_voxel_samples(hr_img_crop.contiguous())
        _, hr_mask_samples = to_voxel_samples(hr_mask_crop.contiguous())
        
        # 在连续空间中随机抽取 batch 个点进行网络监督
        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            hr_mask_samples = hr_mask_samples[sample_lst]

        # 计算每个坐标点所代表的 3D 细胞单元大小 (2 / 分辨率)
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-1] # X 轴物理宽度
        cell[:, 1] *= 2 / hr_img_crop.shape[-2] # Y 轴物理高度
        cell[:, 2] *= 2 / hr_img_crop.shape[-3] # Z 轴物理深度

        return {
            'inp': lr_crop.contiguous(), 
            'coord': hr_coord, 
            'cell': cell, 
            'gt': hr_rgb, 
            'gt_mask': hr_mask_samples, 
            'is_paired': True, 
            'img_hr_dense': hr_img_crop.contiguous() # 🌟 新增：把密集的 3D GT 块一并传给验证循环！
        }

def to_pixel_samples_2d(img):
    """将 2D 图像转换为连续的 [-1, 1] 归一化坐标和像素值"""
    coord, rgb = utils.make_coord(img.shape[-2:], flatten=True), img.view(img.shape[0], -1).t()
    return coord, rgb

@register('sr-2.5d-wrapper')
class SR25DWrapper(torch.utils.data.Dataset):
    """
    2.5D INR 核心预处理模块。
    执行 2D 随机裁剪、双切片通道拼接，并生成携带相对深度的隐式坐标 (X, Y, Z_rel)。
    """
    def __init__(self, dataset, inp_size=48, sample_q=9216, augment=True, **kwargs):
        self.dataset = dataset
        self.inp_size = inp_size
        self.sample_q = sample_q
        self.augment = augment

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        # 增加 Channel 维度 (1, Y, X)
        img_lr_0 = dataset_out['img_lr_0'].unsqueeze(0)
        img_lr_1 = dataset_out['img_lr_1'].unsqueeze(0)
        img_hr = dataset_out['img_hr'].unsqueeze(0)
        mask_hr = dataset_out['mask_hr'].unsqueeze(0)
        
        k_offset = dataset_out['k_offset']
        scale_z = dataset_out['scale_z']

        _, h_lr, w_lr = img_lr_0.shape
        
        # 🚨 因为是在纯 XY 面上操作，LR 和 HR 的空间裁剪尺寸是完全一致的！
        crop_size = self.inp_size

        # --- 动态镜像填充 ---
        pad_h = max(0, crop_size - h_lr)
        pad_w = max(0, crop_size - w_lr)

        if pad_h > 0 or pad_w > 0:
            pad_tuple = (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2)
            img_lr_0 = F.pad(img_lr_0, pad_tuple, mode='reflect')
            img_lr_1 = F.pad(img_lr_1, pad_tuple, mode='reflect')
            img_hr = F.pad(img_hr, pad_tuple, mode='reflect')
            mask_hr = F.pad(mask_hr, pad_tuple, mode='reflect')
            _, h_lr, w_lr = img_lr_0.shape

        # --- 🎲 随机生成 2D 裁剪起始点 ---
        i_h = random.randint(0, h_lr - crop_size)
        i_w = random.randint(0, w_lr - crop_size)
        
        lr_0_crop = img_lr_0[:, i_h:i_h+crop_size, i_w:i_w+crop_size]
        lr_1_crop = img_lr_1[:, i_h:i_h+crop_size, i_w:i_w+crop_size]
        hr_img_crop = img_hr[:, i_h:i_h+crop_size, i_w:i_w+crop_size]
        hr_mask_crop = mask_hr[:, i_h:i_h+crop_size, i_w:i_w+crop_size]

        # --- 🚨 严格同步的数据增强 ---
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5 # XY 面是各向同性的，允许对角线转置！

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            lr_0_crop = augment_fn(lr_0_crop)
            lr_1_crop = augment_fn(lr_1_crop)
            hr_img_crop = augment_fn(hr_img_crop)
            hr_mask_crop = augment_fn(hr_mask_crop)

        # --- ✨ 核心组装：堆叠 LR 通道 ---
        # 现在的输入变为 (2, H, W)
        lr_stacked = torch.cat([lr_0_crop, lr_1_crop], dim=0)

        # --- 🌐 转换像素为坐标采样点 ---
        # 注意！这里用的依然是你原本 utils 里的 make_coord，生成的是 (N, 2) 的 2D 坐标
        import utils
        hr_coord = utils.make_coord(hr_img_crop.shape[-2:], flatten=True)
        #hr_rgb = hr_img_crop.view(hr_img_crop.shape[0], -1).t()
        #hr_mask_samples = hr_mask_crop.view(hr_mask_crop.shape[0], -1).t()
        hr_rgb = hr_img_crop.contiguous().view(hr_img_crop.shape[0], -1).t()
        hr_mask_samples = hr_mask_crop.contiguous().view(hr_mask_crop.shape[0], -1).t()
        
        # 🌟 最关键的一步：将 2D 坐标扩展为带有相对深度的 3D 隐式坐标 🌟
        # 我们将 k 映射到 [-1, 1] 之间以匹配 X 和 Y 的坐标尺度
        # 例如 scale=4: k=0 -> -1.0, k=1 -> -0.33, k=2 -> 0.33, k=3 -> 1.0
        z_rel_value = (k_offset / (scale_z - 1)) * 2 - 1 if scale_z > 1 else 0.0
        z_rel_tensor = torch.full((hr_coord.shape[0], 1), z_rel_value, dtype=torch.float32)
        
        # 新的隐式坐标拼接为 (X, Y, Z_rel)
        hr_coord_3d = torch.cat([hr_coord, z_rel_tensor], dim=-1)
        
        # 随机稀疏打点采样
        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord_3d), self.sample_q, replace=False)
            hr_coord_3d = hr_coord_3d[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            hr_mask_samples = hr_mask_samples[sample_lst]

        # 细胞体积 (此时为 3D 概念)
        cell = torch.ones_like(hr_coord_3d)
        cell[:, 0] *= 2 / hr_img_crop.shape[-1]
        cell[:, 1] *= 2 / hr_img_crop.shape[-2]
        cell[:, 2] *= 2 / scale_z # Z 轴单元跨度

        return {
            'inp': lr_stacked.contiguous(),     # (2, 48, 48)
            'coord': hr_coord_3d,               # (N, 3) 
            'cell': cell,                       # (N, 3)
            'gt': hr_rgb,                       # (N, 1)
            'gt_mask': hr_mask_samples,         # (N, 1)
            'is_paired': True,
            'img_hr_dense': hr_img_crop.contiguous(), 
            'mask_hr_dense': hr_mask_crop.contiguous()
        }

@register('sr-gaussian-paired')
class ScaleDownsampled_gaussian_paired(Dataset):

    def __init__(self, dataset, inp_size=48, augment=False, sample_q=None, scale=1):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        self.scale = scale

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        # ✨ 判断核心：是真实的配对数据（路线B），还是单图数据（路线A）
        is_paired = ('img_lr' in dataset_out)
        
        if is_paired:
            # ==================================================
            # 路线 B: 真实物理配对 (60nm LR + 15nm HR + 15nm SDF)
            # ==================================================
            img_lr = dataset_out['img_lr']
            img_hr = dataset_out['img_hr']
            mask_hr = dataset_out.get('mask_hr', None)

            _, h_lr, w_lr = img_lr.shape
            
            # LR 是基准块，HR 只在 Z 轴（图像的高度 H）上放大 scale 倍，宽度不变！
            crop_h_lr = self.inp_size

            #crop_w_lr = self.inp_size
            #####################################################################################################################################
            # 假设原本是正方形裁剪: crop_h_lr = self.inp_size, crop_w_lr = self.inp_size
            # 当 scale == 1 时，将水平方向裁剪宽度扩大 4 倍 (例如 48 -> 192)，
            # 这样 HR Patch 总像素数依然是 48 * 192 = 9216 > sample_q，与 4x 拥有完全相同的物理面积和独立采样点数！
            if self.scale == 1:
                crop_w_lr = min(w_lr, self.inp_size * 4)
            else:
                crop_w_lr = self.inp_size
            #####################################################################################################################################

            crop_h_hr = round(self.inp_size * self.scale)
            crop_w_hr = self.inp_size

            if self.scale == 1:
                crop_w_hr = crop_w_lr

            # --- ✨ 动态镜像填充 (以 60nm LR 为基准) ✨ ---
            pad_h_lr = max(0, crop_h_lr - h_lr)
            pad_w_lr = max(0, crop_w_lr - w_lr)

            if pad_h_lr > 0 or pad_w_lr > 0:


                pad_left = pad_w_lr // 2
                pad_right = pad_w_lr - pad_left

                pad_top = pad_h_lr // 2
                pad_bottom = pad_h_lr - pad_top
                
                #img_lr = F.pad(img_lr, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')

                ##########################################################################################################################
                # 修改后：安全保护版
                _, h_dim, w_dim = img_lr.shape  # 或者根据你的张量维度调整获取方式

                # 核心保护：reflect 模式下，单边 padding 绝对不能大于等于对应维度的长度 - 1
                pad_top = min(pad_top, h_dim - 1 if h_dim > 1 else 0)
                pad_bottom = min(pad_bottom, h_dim - 1 if h_dim > 1 else 0)
                pad_left = min(pad_left, w_dim - 1 if w_dim > 1 else 0)
                pad_right = min(pad_right, w_dim - 1 if w_dim > 1 else 0)

                img_lr = F.pad(img_lr, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
                ##########################################################################################################################
                
                # 严格按照物理各向异性比例对 HR 进行填充
                pad_top_hr = round(pad_top * self.scale)
                pad_bottom_hr = round(pad_bottom * self.scale)
                img_hr = F.pad(img_hr, (pad_left, pad_right, pad_top_hr, pad_bottom_hr), mode='reflect')
                if mask_hr is not None:
                    mask_hr = F.pad(mask_hr, (pad_left, pad_right, pad_top_hr, pad_bottom_hr), mode='reflect')
                
                _, h_lr, w_lr = img_lr.shape

            ##########################################################################################################################
            # 修改后：动态安全裁剪保护
            # 如果当前图像尺寸小于裁剪窗口大小，则自动将裁剪窗口缩小为当前图像大小（或者将图像 Pad 到足够大）
            if h_lr < crop_h_lr:
                crop_h_lr = h_lr
                # 如果代码中还有对应的 HR 尺度裁剪，也需要等比例缩放调整
                # crop_h_hr = int(crop_h_lr * scale) 

            if w_lr < crop_w_lr:
                crop_w_lr = w_lr
                # crop_w_hr = int(crop_w_lr * scale)

            # 确保 randrange 范围非负
            ##########################################################################################################################
            
            # 生成随机裁剪起始点 (在 LR 尺度上生成)
            i_lr = random.randint(0, h_lr - crop_h_lr)
            j_lr = random.randint(0, w_lr - crop_w_lr)
            
            # 映射到 HR 的起始点
            i_hr = round(i_lr * self.scale)
            j_hr = j_lr
            
            lr_crop = img_lr[:, i_lr:i_lr+crop_h_lr, j_lr:j_lr+crop_w_lr]
            hr_img_crop = img_hr[:, i_hr:i_hr+crop_h_hr, j_hr:j_hr+crop_w_hr]
            hr_mask_crop = mask_hr[:, i_hr:i_hr+crop_h_hr, j_hr:j_hr+crop_w_hr] if mask_hr is not None else None

        else:
            # ==================================================
            # 路线 A: 传统单图模式 (依靠 Train 脚本里的 self.degrade)
            # ==================================================
            if isinstance(dataset_out, dict):
                img = dataset_out['img']
                mask = dataset_out.get('mask', None)
            else:
                img = dataset_out
                mask = None

            _, h, w = img.shape
            crop_size = round(self.inp_size * self.scale) 

            pad_h = max(0, crop_size - h)
            pad_w = max(0, crop_size - w)

            if pad_h > 0 or pad_w > 0:
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                
                img = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
                if mask is not None:
                    mask = F.pad(mask, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
                
                _, h, w = img.shape

            i = random.randint(0, h - crop_size)
            j = random.randint(0, w - crop_size)
            
            hr_img_crop = img[:, i:i+crop_size, j:j+crop_size]
            hr_mask_crop = mask[:, i:i+crop_size, j:j+crop_size] if mask is not None else None
            
            # 占位：路线A没有真实的lr_crop，传入hr_img_crop，后续 Trainer 会将其 degrade
            lr_crop = hr_img_crop 

        # --- 🚨 严格同步的数据增强逻辑 🚨 ---
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            if is_paired:
                # 致命预警：物理配对模式下，Z轴和X/Y轴分辨率不同，
                # 绝对不能做对角线转置！否则会彻底破坏 FIB-SEM 各向异性的空间对应关系！
                dflip = False

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            hr_img_crop = augment_fn(hr_img_crop)
            if hr_mask_crop is not None:
                hr_mask_crop = augment_fn(hr_mask_crop)
            if is_paired:
                lr_crop = augment_fn(lr_crop)
        # ----------------------------------------------

        # 转换像素为坐标采样点 (INR 所需格式)
        hr_coord, hr_rgb = to_pixel_samples(hr_img_crop.contiguous())
        
        # ✨ 打包输入，并向外部传递 is_paired 标志，告诉 Trainer 要不要执行 self.degrade
        ret = {'inp': lr_crop.contiguous(), 'is_paired': is_paired}
        
        # 采样坐标点
        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            # 修改后（自动判断是否需要开启有放回抽样，保证返回的张量长度恒为 self.sample_q）：
            #need_replace = len(hr_coord) < self.sample_q
            #sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=need_replace)
            
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            
            if hr_mask_crop is not None:
                hr_mask_samples = to_pixel_samples(hr_mask_crop.contiguous())[1]
                hr_mask_samples = hr_mask_samples[sample_lst]
                ret['gt_mask'] = hr_mask_samples # 传递真实的 SDF

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-2]
        cell[:, 1] *= 2 / hr_img_crop.shape[-1]

        ret['coord'] = hr_coord
        ret['cell'] = cell
        ret['gt'] = hr_rgb
        ret['scale'] = self.scale

        return ret

@register('sr-gaussian-artificial-ablation')
class ScaleDownsampled_gaussian_artificial_ablation(torch.utils.data.Dataset):
    """
    消融实验专属 Wrapper：
    读取 XZ/YZ 的配对数据，但将 15nm HR 图像作为 inp 抛出（供外部人工退化），
    同时保留真实的 60nm 物理断层 LR，命名为 'physical_lr' 备查。
    """
    def __init__(self, dataset, inp_size=48, augment=False, sample_q=None, scale=1):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        self.scale = scale

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        # 提取真实物理配对数据
        img_lr = dataset_out['img_lr']
        img_hr = dataset_out['img_hr']
        mask_hr = dataset_out.get('mask_hr', None)

        _, h_lr, w_lr = img_lr.shape
        
        # 裁剪尺寸设定：LR作为基准尺寸
        crop_h_lr = self.inp_size
        crop_w_lr = self.inp_size
        crop_h_hr = round(self.inp_size * self.scale)
        crop_w_hr = self.inp_size

        # --- 动态镜像填充 (以 LR 为基准) ---
        pad_h_lr = max(0, crop_h_lr - h_lr)
        pad_w_lr = max(0, crop_w_lr - w_lr)

        if pad_h_lr > 0 or pad_w_lr > 0:
            pad_left = pad_w_lr // 2
            pad_right = pad_w_lr - pad_left
            pad_top = pad_h_lr // 2
            pad_bottom = pad_h_lr - pad_top
            
            img_lr = F.pad(img_lr, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            
            pad_top_hr = round(pad_top * self.scale)
            pad_bottom_hr = round(pad_bottom * self.scale)
            img_hr = F.pad(img_hr, (pad_left, pad_right, pad_top_hr, pad_bottom_hr), mode='reflect')
            if mask_hr is not None:
                mask_hr = F.pad(mask_hr, (pad_left, pad_right, pad_top_hr, pad_bottom_hr), mode='reflect')
            
            _, h_lr, w_lr = img_lr.shape

        # --- 对齐裁剪 ---
        i_lr = random.randint(0, h_lr - crop_h_lr)
        j_lr = random.randint(0, w_lr - crop_w_lr)
        i_hr = round(i_lr * self.scale)
        j_hr = j_lr
        
        # 切出真实的 LR 和 HR
        physical_lr_crop = img_lr[:, i_lr:i_lr+crop_h_lr, j_lr:j_lr+crop_w_lr]
        hr_img_crop = img_hr[:, i_hr:i_hr+crop_h_hr, j_hr:j_hr+crop_w_hr]
        hr_mask_crop = mask_hr[:, i_hr:i_hr+crop_h_hr, j_hr:j_hr+crop_w_hr] if mask_hr is not None else None

        # 🚨 核心逻辑：将高清 HR 图像作为待退化的母本
        inp_for_degrade = hr_img_crop 

        # --- 严格同步的数据增强 ---
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            # 物理各向异性 Z轴 不能做对角线转置
            dflip = False 

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            hr_img_crop = augment_fn(hr_img_crop)
            inp_for_degrade = augment_fn(inp_for_degrade)
            physical_lr_crop = augment_fn(physical_lr_crop)
            if hr_mask_crop is not None:
                hr_mask_crop = augment_fn(hr_mask_crop)

        # --- 转换像素为坐标采样点 ---
        hr_coord, hr_rgb = to_pixel_samples(hr_img_crop.contiguous())
        # 假设你的 Z 轴降采样发生在 H 维度，并且物理切片 phase 为 0
        #hr_coord, hr_rgb = to_pixel_samples_phased(hr_img_crop.contiguous(), scale=self.scale, phase=0)
        

        # ✨ 打包输出字典
        ret = {
            'inp': inp_for_degrade.contiguous(),          # 传给 trainer 做降采样的 HR 图像
            'physical_lr': physical_lr_crop.contiguous(), # 真实物理断层，仅保留备查，网络不使用
            'is_paired': False                            # 强制设为 False，提醒外部这是一个单图退化逻辑
        }
        
        # --- 坐标采样 ---
        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            
            if hr_mask_crop is not None:
                hr_mask_samples = to_pixel_samples(hr_mask_crop.contiguous())[1]
                hr_mask_samples = hr_mask_samples[sample_lst]
                ret['gt_mask'] = hr_mask_samples 

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-2]
        cell[:, 1] *= 2 / hr_img_crop.shape[-1]

        ret['coord'] = hr_coord
        ret['cell'] = cell
        ret['gt'] = hr_rgb
        ret['scale'] = self.scale

        return ret

@register('synthetic-orthogonal-wrapper')
class SyntheticOrthogonalWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, inp_size=48, scale_z=4, sample_q=2304, noise_level=0.02, augment=True, **kwargs):
        self.dataset = dataset
        self.inp_size = inp_size
        self.scale_z = scale_z
        self.sample_q = sample_q
        self.noise_level = noise_level
        self.augment = augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        img_hr = dataset_out['img_hr'].unsqueeze(0)  # (1, H, W)
        mask_hr = dataset_out['mask_hr'].unsqueeze(0) # (1, H, W)
        
        # --- 随机裁剪 ---
        _, h_img, w_img = img_hr.shape
        crop_size = self.inp_size
        
        pad_h = max(0, crop_size - h_img)
        pad_w = max(0, crop_size - w_img)
        if pad_h > 0 or pad_w > 0:
            pad_tuple = (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2)
            img_hr = F.pad(img_hr, pad_tuple, mode='reflect')
            mask_hr = F.pad(mask_hr, pad_tuple, mode='reflect')
            _, h_img, w_img = img_hr.shape
            
        i_h = random.randint(0, h_img - crop_size)
        i_w = random.randint(0, w_img - crop_size)
        
        hr_img_crop = img_hr[:, i_h:i_h+crop_size, i_w:i_w+crop_size]
        hr_mask_crop = mask_hr[:, i_h:i_h+crop_size, i_w:i_w+crop_size]
        
        # --- 🚨 物理约束的数据增强 ---
        # 注意：侧面的 Z 轴和 X/Y 轴物理意义不同，绝对不能做对角线转置 (transpose)！
        # 我们只能做水平翻转 (即 X/Y 轴翻转)
        if self.augment:
            if random.random() < 0.5:
                hr_img_crop = hr_img_crop.flip(-1)
                hr_mask_crop = hr_mask_crop.flip(-1)

        # --- ✨ 核心魔法：人工各向异性退化 ---
        # 扩展为 4D Tensor 以便 interpolate 使用: (Batch, Channel, H_z, W_xy)
        hr_tensor_4d = hr_img_crop.unsqueeze(0)
        
        # 1. 仅压缩 Z 轴 (高度)，X/Y 轴 (宽度) 保持 1.0 倍不变！
        lr_down = F.interpolate(
            hr_tensor_4d, 
            scale_factor=(1.0 / self.scale_z, 1.0), 
            mode='bicubic', 
            align_corners=False
        )
        
        # 2. 重新放大回原尺寸，造成单向的“拉扯感模糊”
        lr_blur = F.interpolate(
            lr_down, 
            size=(crop_size, crop_size), 
            mode='bicubic', 
            align_corners=False
        )
        
        lr_img_crop = lr_blur.squeeze(0) # 变回 (1, H, W)
        
        # 3. 施加人工噪声
        if self.noise_level > 0:
            noise = torch.randn_like(lr_img_crop) * self.noise_level
            lr_img_crop = torch.clamp(lr_img_crop + noise, 0.0, 1.0)
            
        # --- 🌐 转换像素为坐标采样点 (恢复标准 2D INR 格式) ---
        import utils
        hr_coord = utils.make_coord(hr_img_crop.shape[-2:], flatten=True)
        hr_rgb = hr_img_crop.contiguous().view(hr_img_crop.shape[0], -1).t()
        hr_mask_samples = hr_mask_crop.contiguous().view(hr_mask_crop.shape[0], -1).t()
        
        if self.sample_q is not None:
            actual_sample_q = min(len(hr_coord), self.sample_q)
            sample_lst = np.random.choice(len(hr_coord), actual_sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            hr_mask_samples = hr_mask_samples[sample_lst]
            
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-1]
        cell[:, 1] *= 2 / hr_img_crop.shape[-2]
        
        return {
            'inp': lr_img_crop.contiguous(),  # 这是被单向退化的单通道图像
            'coord': hr_coord,                # 标准 2D 坐标
            'cell': cell,                     
            'gt': hr_rgb,                     
            'gt_mask': hr_mask_samples,       
            'img_hr_dense': hr_img_crop.contiguous(),
            'mask_hr_dense': hr_mask_crop.contiguous()
        }

@register('val-orthogonal-wrapper-patch')
class ValOrthogonalWrapperPatch(torch.utils.data.Dataset):
    """
    Patch版验证包装器：中心裁剪 + sample_q 采样。
    极速验证，绝不爆显存！
    """
    def __init__(self, dataset, inp_size=48, sample_q=9216, **kwargs):
        self.dataset = dataset
        self.inp_size = inp_size
        self.sample_q = sample_q

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data = self.dataset[idx]
        
        lr_img = data['lr'].unsqueeze(0)
        hr_img = data['hr'].unsqueeze(0)
        hr_sdf = data['sdf'].unsqueeze(0)
        scale_z = data['scale_z']

        _, H_lr, W_lr = lr_img.shape
        
        crop_h_lr = self.inp_size
        crop_w_lr = self.inp_size
        crop_h_hr = self.inp_size * scale_z
        crop_w_hr = self.inp_size

        # 边缘 Padding 防越界
        pad_h = max(0, crop_h_lr - H_lr)
        pad_w = max(0, crop_w_lr - W_lr)
        if pad_h > 0 or pad_w > 0:
            lr_img = F.pad(lr_img, (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2), mode='reflect')
            hr_img = F.pad(hr_img, (pad_w//2, pad_w - pad_w//2, (pad_h//2)*scale_z, (pad_h - pad_h//2)*scale_z), mode='reflect')
            hr_sdf = F.pad(hr_sdf, (pad_w//2, pad_w - pad_w//2, (pad_h//2)*scale_z, (pad_h - pad_h//2)*scale_z), mode='reflect')
            _, H_lr, W_lr = lr_img.shape

        # 🌟 核心：中心裁剪 (Center Crop)，保证每个 Epoch 验证的区域相同，指标曲线平滑
        i_h = (H_lr - crop_h_lr) // 2
        i_w = (W_lr - crop_w_lr) // 2

        lr_crop = lr_img[:, i_h:i_h+crop_h_lr, i_w:i_w+crop_w_lr]
        hr_crop = hr_img[:, i_h*scale_z:(i_h+crop_h_lr)*scale_z, i_w:i_w+crop_w_lr]
        sdf_crop = hr_sdf[:, i_h*scale_z:(i_h+crop_h_lr)*scale_z, i_w:i_w+crop_w_lr]

        # 坐标生成
        import utils
        import numpy as np
        hr_coord = utils.make_coord(hr_crop.shape[-2:], flatten=True)
        hr_rgb = hr_crop.contiguous().view(1, -1).t()
        hr_mask = sdf_crop.contiguous().view(1, -1).t()

        # 🌟 核心：按 sample_q 进行稀疏采样
        if self.sample_q is not None:
            np.random.seed(idx) # 固定采样的随机种子
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            hr_mask = hr_mask[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_crop.shape[-1]
        cell[:, 1] *= 2 / hr_crop.shape[-2]

        return {
            'inp': lr_crop.contiguous(),
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb,
            'gt_mask': hr_mask
        }

@register('sr-orthogonal-val-wrapper')
class SROrthogonalValWrapper(torch.utils.data.Dataset):
    """
    XZ/YZ 平面真实断层专属验证包装器。
    不做退化，只负责为不等尺寸的 LR 和 HR 生成对应的 2D 查询坐标。
    """
    def __init__(self, dataset, **kwargs):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        # 增加 Channel 维度 -> (1, H, W)
        lr_img = dataset_out['lr'].unsqueeze(0)   # 高度是 Z_lr
        hr_img = dataset_out['hr'].unsqueeze(0)   # 高度是 Z_hr (通常是 Z_lr * 4)
        hr_sdf = dataset_out['sdf'].unsqueeze(0)

        # 🌐 根据 HR 的真实 15nm 尺寸，生成密集的 INR 目标坐标
        import utils
        hr_coord = utils.make_coord(hr_img.shape[-2:], flatten=True)
        hr_rgb = hr_img.contiguous().view(1, -1).t()
        hr_mask = hr_sdf.contiguous().view(1, -1).t()

        # 生成 Cell (决定了查询像素的绝对面积大小)
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img.shape[-1]
        cell[:, 1] *= 2 / hr_img.shape[-2]

        return {
            'inp': lr_img.contiguous(),        # 喂给 RDN 的真实 60nm 侧面图像
            'coord': hr_coord,                 # 要求输出 15nm 致密分辨率的坐标
            'cell': cell,
            'gt': hr_rgb,
            'gt_mask': hr_mask,
            'img_hr_dense': hr_img.contiguous(), 
            'mask_hr_dense': hr_sdf.contiguous() 
        }

@register('sr-anisotropic-paired')
class SRAnisotropicPaired(Dataset):
    def __init__(self, dataset, inp_size=48, augment=True, sample_q=None, scale_z=4, scale=None, **kwargs):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        #self.scale_z = scale_z

        # 如果框架非要传 scale，我们就兼容一下；否则以我们特制的 scale_z 为准
        self.scale_z = scale_z if scale_z is not None else scale

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        img_lr = data['img_lr']   # (1, Z_lr, X)
        img_hr = data['img_hr']   # (1, Z_hr, X)
        mask_hr = data['mask_hr'] # (1, Z_hr, X)

        _, Z_lr, X = img_lr.shape

        # 1. 动态 Padding 防止切片太小无法裁剪
        crop_lr_z = self.inp_size
        crop_lr_x = self.inp_size
        
        pad_z = max(0, crop_lr_z - Z_lr)
        pad_x = max(0, crop_lr_x - X)

        if pad_z > 0 or pad_x > 0:
            pad_left = pad_x // 2
            pad_right = pad_x - pad_left
            pad_top = pad_z // 2
            pad_bottom = pad_z - pad_top
            
            img_lr = F.pad(img_lr, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            
            # HR 需要按照 scale_z 倍率进行 pad
            pad_top_hr = pad_top * self.scale_z
            pad_bottom_hr = pad_bottom * self.scale_z
            
            img_hr = F.pad(img_hr, (pad_left, pad_right, pad_top_hr, pad_bottom_hr), mode='reflect')
            mask_hr = F.pad(mask_hr, (pad_left, pad_right, pad_top_hr, pad_bottom_hr), mode='reflect')
            
            _, Z_lr, X = img_lr.shape

        # 2. 各向异性同步裁剪
        i_lr = random.randint(0, Z_lr - crop_lr_z)
        j = random.randint(0, X - crop_lr_x)

        i_hr = i_lr * self.scale_z
        crop_hr_z = crop_lr_z * self.scale_z

        lr_crop = img_lr[:, i_lr:i_lr+crop_lr_z, j:j+crop_lr_x]
        hr_img_crop = img_hr[:, i_hr:i_hr+crop_hr_z, j:j+crop_lr_x]
        hr_mask_crop = mask_hr[:, i_hr:i_hr+crop_hr_z, j:j+crop_lr_x]

        # 3. 严格同步的数据增强
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            lr_crop = augment_fn(lr_crop)
            hr_img_crop = augment_fn(hr_img_crop)
            hr_mask_crop = augment_fn(hr_mask_crop)

        # 4. 转换为 INR 坐标系
        hr_coord, hr_rgb = to_pixel_samples(hr_img_crop.contiguous())
        _, hr_mask_samples = to_pixel_samples(hr_mask_crop.contiguous())

        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            hr_mask_samples = hr_mask_samples[sample_lst]

        # 5. 生成对应的 cell (表示每个采样点代表的物理面积)
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-2]
        cell[:, 1] *= 2 / hr_img_crop.shape[-1]

        return {
            'inp': lr_crop,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb,
            'gt_mask': hr_mask_samples
        }

@register('sr-gaussian-normal')
class ScaleDownsampled_gaussian_normal(Dataset):
    def __init__(self, dataset, inp_size=48, augment=False, sample_q=None, scale=1):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        self.scale = scale

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        if isinstance(dataset_out, dict):
            img = dataset_out['img']
            mask = dataset_out.get('mask', None)
            normal = dataset_out.get('normal', None) # ✨ 提取 normal
        else:
            img = dataset_out
            mask = None
            normal = None

        _, h, w = img.shape
        crop_size = round(self.inp_size * self.scale)

        # --- 动态镜像填充 ---
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)

        if pad_h > 0 or pad_w > 0:
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            
            img = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            if mask is not None:
                mask = F.pad(mask, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            if normal is not None:
                normal = F.pad(normal, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            _, h, w = img.shape

        # --- 随机裁剪 ---
        i = random.randint(0, h - crop_size)
        j = random.randint(0, w - crop_size)
        
        hr_img_crop = img[:, i:i+crop_size, j:j+crop_size]
        if mask is not None:
            hr_mask_crop = mask[:, i:i+crop_size, j:j+crop_size]
        if normal is not None:
            hr_normal_crop = normal[:, i:i+crop_size, j:j+crop_size]

        # --- 🚨 严格且符合物理定律的数据增强逻辑 🚨 ---
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            hr_img_crop = augment_fn(hr_img_crop)
            if mask is not None:
                hr_mask_crop = augment_fn(hr_mask_crop)
                
            if normal is not None:
                hr_normal_crop = augment_fn(hr_normal_crop)
                # ✨ 法向量独占的“物理朝向修正”逻辑 ✨
                # 法向量的通道顺序我们定为了 (3, H, W)，对应 (X, Y, Z)
                if hflip: 
                    # 水平翻转 (反转最后一维/宽度)，物理 X 朝向必须取反
                    hr_normal_crop[0, :, :] = -hr_normal_crop[0, :, :] 
                if vflip: 
                    # 垂直翻转 (反转倒数第二维/高度)，物理 Y 朝向必须取反
                    hr_normal_crop[1, :, :] = -hr_normal_crop[1, :, :]
                if dflip: 
                    # 对角线转置 (交换高和宽)，物理 X 和 Y 朝向必须互换
                    hr_normal_crop = hr_normal_crop[[1, 0, 2], :, :]

        # --- 转换像素为坐标采样点 ---
        hr_coord, hr_rgb = to_pixel_samples(hr_img_crop.contiguous())
        ret = {'inp': hr_img_crop}
        
        # --- 采样坐标点 ---
        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            
            if mask is not None:
                hr_mask_samples = to_pixel_samples(hr_mask_crop.contiguous())[1]
                ret['gt_mask'] = hr_mask_samples[sample_lst]
                
            if normal is not None:
                hr_normal_samples = to_pixel_samples(hr_normal_crop.contiguous())[1]
                # hr_normal_samples 形状是 (N, 3)，提取对应的点
                ret['gt_normal'] = hr_normal_samples[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-2]
        cell[:, 1] *= 2 / hr_img_crop.shape[-1]

        ret['coord'] = hr_coord
        ret['cell'] = cell
        ret['gt'] = hr_rgb
        ret['scale'] = self.scale

        return ret

@register('sr-gaussian-edge')
class ScaleDownsampled_gaussian_edge(Dataset):
    def __init__(self, dataset, inp_size=48, augment=False, sample_q=None, scale=1):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        self.scale = scale

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        dataset_out = self.dataset[idx]
        
        img = dataset_out['img']
        edge = dataset_out['edge']
        mask = dataset_out.get('mask', None)

        _, h, w = img.shape
        crop_size = round(self.inp_size * self.scale)

        # --- 动态镜像填充 ---
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)

        if pad_h > 0 or pad_w > 0:
            import torch.nn.functional as F
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            
            img = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            edge = F.pad(edge, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            if mask is not None:
                mask = F.pad(mask, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
            _, h, w = img.shape

        # --- 随机裁剪 ---
        i = random.randint(0, h - crop_size)
        j = random.randint(0, w - crop_size)
        
        hr_img_crop = img[:, i:i+crop_size, j:j+crop_size]
        hr_edge_crop = edge[:, i:i+crop_size, j:j+crop_size]
        if mask is not None:
            hr_mask_crop = mask[:, i:i+crop_size, j:j+crop_size]

        # --- 🚨 严格同步的数据增强 ---
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment_fn(x):
                if hflip: x = x.flip(-2)
                if vflip: x = x.flip(-1)
                if dflip: x = x.transpose(-2, -1)
                return x

            hr_img_crop = augment_fn(hr_img_crop)
            hr_edge_crop = augment_fn(hr_edge_crop)
            if mask is not None:
                hr_mask_crop = augment_fn(hr_mask_crop)

        # --- 转换像素为坐标采样点 ---
        # 💡 极度关键：这里的 hr_rgb 是监督目标，必须仅从 hr_img_crop 采样！
        # 绝对不能让网络去学着重建边缘图。
        hr_coord, hr_rgb = to_pixel_samples(hr_img_crop.contiguous())
        
        # --- 🚀 核心：将原图和边缘图在 Channel 维度拼接为双通道输入 ---
        # hr_img_crop 是 (1, H, W)，hr_edge_crop 也是 (1, H, W)
        # 拼接后 inp_combined 变成 (2, H, W)
        inp_combined = torch.cat([hr_img_crop, hr_edge_crop], dim=0) 
        ret = {'inp': inp_combined}
        
        # --- 采样坐标点 ---
        if self.sample_q is not None:
            sample_lst = np.random.choice(len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]
            
            if mask is not None:
                hr_mask_samples = to_pixel_samples(hr_mask_crop.contiguous())[1]
                ret['gt_mask'] = hr_mask_samples[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / hr_img_crop.shape[-2]
        cell[:, 1] *= 2 / hr_img_crop.shape[-1]

        ret['coord'] = hr_coord
        ret['cell'] = cell
        ret['gt'] = hr_rgb  # 网络只负责恢复原始灰度
        ret['scale'] = self.scale

        return ret

@register('sr-inference-volume-3d')
class SRInferenceVolume3DWrapper(torch.utils.data.Dataset):
    """纯推理阶段的 Wrapper：不进行裁剪，对整张 3D Volume 生成目标密集坐标"""
    def __init__(self, dataset, scale=4, **kwargs):
        self.dataset = dataset
        self.scale = scale

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img_lr = self.dataset[idx]['img'] # (1, Z_lr, Y, X)
        _, z_lr, y_lr, x_lr = img_lr.shape
        
        # 推理时，我们要生成目标 HR 分辨率的坐标网格
        z_hr = z_lr * self.scale
        
        # 生成 [-1, 1] 范围的 3D 密集坐标
        vz = (torch.arange(z_hr, dtype=torch.float) + 0.5) / z_hr * 2 - 1
        vy = (torch.arange(y_lr, dtype=torch.float) + 0.5) / y_lr * 2 - 1
        vx = (torch.arange(x_lr, dtype=torch.float) + 0.5) / x_lr * 2 - 1
        
        grid_z, grid_y, grid_x = torch.meshgrid(vz, vy, vx, indexing='ij')
        coord = torch.stack([grid_x, grid_y, grid_z], dim=-1).view(-1, 3)
        
        # 计算 Cell 尺寸
        cell = torch.ones_like(coord)
        cell[:, 0] *= 2 / x_lr
        cell[:, 1] *= 2 / y_lr
        cell[:, 2] *= 2 / z_hr
        
        return {
            'inp': img_lr,
            'coord': coord,
            'cell': cell,
            'is_paired': True,  # 设为 True 欺骗 Trainer，防止其调用 2D 模糊降解
            'gt': torch.zeros_like(coord[:, :1]) # 塞入一个全 0 的假 GT，防止测试脚本在拆包时报错
        }