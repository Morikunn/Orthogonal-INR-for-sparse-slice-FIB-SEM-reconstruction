import os
import json
from PIL import Image
import pdb
import pickle
from skimage import io
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from datasets import register

from utils import make_coord
import tifffile


@register('image-folder')
class ImageFolder(Dataset):
    def __init__(self, root_path, split_file=None, split_key=None, first_k=None,
                 repeat=1, cache=None, rank=0, ngpu=1):

        self.repeat = repeat
        self.cache = cache
        if split_file is None:
            filenames = sorted(os.listdir(root_path))
        else:
            with open(split_file, 'r') as f:
                filenames = json.load(f)[split_key]
        if first_k is not None:
            filenames = filenames[:first_k]

        if ngpu != 1:
            chop = len(filenames) // ngpu
            filenames = filenames[rank * chop:(rank + 1) * chop]

        self.files = []
        for filename in filenames:
            if filename == 'bin':
                continue
            file = os.path.join(root_path, filename)

            if cache is None:
                self.files.append(file)
            elif cache == 'in_memory':
                self.files.append(transforms.ToTensor()(
                    Image.open(file)))

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        x = self.files[idx % len(self.files)]
        if self.cache is None:
            return transforms.ToTensor()(Image.open(x))
        elif self.cache == 'in_memory':
            return x


# @register('image-volume')
# class ImageVolume(Dataset):
#     def __init__(self, root_path, first_k=None, repeat=1, rank=0, ngpu=1):
#         self.image = io.imread(root_path)
#         self.repeat = repeat

#         self.length, _, _ = self.image.shape

#         if first_k is not None:
#             self.image = self.image[:first_k]

#     def __len__(self):
#         return self.length * self.repeat

#     def __getitem__(self, idx):
#         x = self.image[idx % self.length]
#         return transforms.ToTensor()(Image.fromarray(x, mode='L'))


@register('image-volume')
class ImageVolume(Dataset):
    def __init__(self, root_path, first_k=None, repeat=1, rank=0, ngpu=1):
        self.repeat = repeat
        self.slices = [] # 用列表来存储每一张 2D 切片

        # 判断传入的是否是文件夹
        if os.path.isdir(root_path):
            print(f"正在从文件夹加载多个体积数据: {root_path}")
            for fname in sorted(os.listdir(root_path)):
                if fname.endswith('.tif') or fname.endswith('.tiff'):
                    vol_path = os.path.join(root_path, fname)
                    vol = io.imread(vol_path) # 读取每个样本的 3D 矩阵
                    
                    # 遍历当前 3D 矩阵的 Z 轴，把每层切片提取出来放入列表中
                    for z in range(vol.shape[0]):
                        self.slices.append(vol[z])
                        
                    print(f"已加载 {fname}, 该样本包含 {vol.shape[0]} 张切片，形状为: {vol.shape}")
            
            print(f"所有样本加载完毕，共计 {len(self.slices)} 张二维切片混合训练。")
        else:
            # 兼容原版的单文件读取逻辑
            vol = io.imread(root_path)
            for z in range(vol.shape[0]):
                self.slices.append(vol[z])

        self.length = len(self.slices)

        if first_k is not None:
            self.slices = self.slices[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 无论原本的尺寸如何，这里都会取出一张完整的二维切片
        # 随后 Wrapper 会自动从中裁剪出固定大小的块（Patch）送入 DataLoader
        x = self.slices[idx % self.length]
        #return transforms.ToTensor()(Image.fromarray(x, mode='L'))
        

        # 1. 显式地将 16-bit 整数 numpy 数组转换为 float32 浮点数
        # 2. 除以 65535.0，将其完美归一化到 [0.0, 1.0] 的区间
        #x_float = x.astype(np.float32) / 65535.0
        if x.max() > 255.0:
            x_float = x.astype(np.float32) / 65535.0
        else:
            x_float = x.astype(np.float32) / 255.0
        
        # 3. 转为 PyTorch 张量，并使用 unsqueeze(0) 手动增加一个 Channel 维度
        # 最终输出的张量形状将是 (1, H, W)，完全符合网络输入标准
        return torch.from_numpy(x_float).unsqueeze(0)

@register('orthogonal-lr-volume')
class OrthogonalLRVolume(Dataset):
    """
    专门为物理退化预训练设计的 Dataset。
    只读取 60nm 步长数据的 XZ 和 YZ 侧面（包含阶梯断层的面）。
    """
    def __init__(self, root_path, first_k=None, repeat=1, rank=0, ngpu=1, **kwargs):
        self.repeat = repeat
        self.slices = []

        print(f"🔥 [退化预训练] 正在加载 60nm 物理侧面切片: {root_path}")
        
        if os.path.isdir(root_path):
            fnames = sorted([f for f in os.listdir(root_path) if f.endswith(('.tif', '.tiff'))])
            for fname in fnames:
                vol = io.imread(os.path.join(root_path, fname))
                
                # 🚨 注意：跳过 XY 平面 (vol[z])，只提取带有 Z 轴跳跃的侧面！
                
                # 提取 XZ 侧面
                for y in range(vol.shape[1]):
                    self.slices.append(np.ascontiguousarray(vol[:, y, :]))
                    
                # 提取 YZ 侧面
                for x in range(vol.shape[2]):
                    self.slices.append(np.ascontiguousarray(vol[:, :, x]))
                
        self.length = len(self.slices)
        print(f"✅ 加载完成，共提取 {self.length} 张物理断层侧面图。")

        if first_k is not None:
            self.slices = self.slices[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        x = self.slices[idx % self.length]
        x_float = x.astype(np.float32) / 65535.0
        return {'img': torch.from_numpy(x_float).unsqueeze(0)}

@register('physical-lr-volume3d')
class PhysicalLRVolume3D(Dataset):
    """
    3D 升维版：专门为物理退化预训练设计的 Dataset。
    直接加载完整的 60nm 3D 体数据，为 3D Contrastive Learning 提供基础数据。
    """
    def __init__(self, root_path, first_k=None, repeat=1000, **kwargs):
        self.repeat = repeat
        self.volumes = []

        print(f"🔥 [退化预训练-3D] 正在加载 60nm 物理 3D 体数据: {root_path}")
        
        if os.path.isdir(root_path):
            fnames = sorted([f for f in os.listdir(root_path) if f.endswith(('.tif', '.tiff'))])
            for fname in fnames:
                vol = io.imread(os.path.join(root_path, fname))
                # 预先归一化到 [0, 1] 并转为 float32
                vol_float = vol.astype(np.float32) / 65535.0
                
                # 转换为 Tensor，增加 Channel 维度 -> (1, Z, Y, X)
                vol_t = torch.from_numpy(vol_float).unsqueeze(0)
                self.volumes.append(vol_t)
                
        self.length = len(self.volumes)
        print(f"✅ 加载完成，共加载 {self.length} 个 3D 物理体数据。")

        if first_k is not None:
            self.volumes = self.volumes[:first_k]
            self.length = len(self.volumes)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 返回 (1, Z, Y, X) 的 Tensor
        return {'img': self.volumes[idx % self.length]}

@register('image-test')
class ImageTest(Dataset):
    def __init__(self, root_path, direction, scale, rank=0, ngpu=1):
        self.image = io.imread(root_path)
        self.shape = self.image.shape
        self.direction = direction
        self.scale = scale

        if direction not in ['xy', 'xz', 'yz']:
            raise ValueError("direction should be xz or yz or xy")

        if self.direction == 'xz':
            self.length = self.shape[1]
        elif self.direction == 'yz':
            self.length = self.shape[2]
        else:
            self.length = self.shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):

        if self.direction == 'xz':
            x = self.image[:, idx % self.length, :]
        elif self.direction == 'yz':
            x = self.image[:, :, idx % self.length]
        else:
            x = self.image[idx % self.length]

        h, w = x.shape
        h = round(h * self.scale)
        coord = make_coord((h, w))
        cell = torch.ones_like(coord)

        cell[:, 0] *= 2 / h
        cell[:, 1] *= 2 / w

        #x_float = x.astype(np.float32) / 65535.0
        #x_float = x.astype(np.float32) / 255.0
        if x.max() > 255.0:
            x_float = x.astype(np.float32) / 65535.0
        else:
            x_float = x.astype(np.float32) / 255.0

        
        

        return {
            'inp': torch.from_numpy(x_float).unsqueeze(0), #transforms.ToTensor()(Image.fromarray(x, mode='L')), # 
            'coord': coord,
            'cell': cell,
            'shape':[h, w]
        }

import torch.nn.functional as F
@register('image-test-phased')
class ImageTestPhased(Dataset):
    def __init__(self, root_path, direction, scale, phase=0, mimic_artificial=False, rank=0, ngpu=1):
        self.image = io.imread(root_path)
        self.shape = self.image.shape
        self.direction = direction
        self.scale = scale
        # ✨ 新增接收 yaml 参数
        self.phase = phase
        self.mimic_artificial = mimic_artificial

        if direction not in ['xy', 'xz', 'yz']:
            raise ValueError("direction should be xz or yz or xy")

        if self.direction == 'xz':
            self.length = self.shape[1]
        elif self.direction == 'yz':
            self.length = self.shape[2]
        else:
            self.length = self.shape[0]

    def __len__(self):
        return self.length

    def mimic_artificial_lr_2d(self, img_tensor):
        """
        在 2D 切片上执行亚像素平移 (Sub-pixel Shift)，模拟人工数学退化的面积中心。
        img_tensor: [1, H, W]
        """
        _, H, W = img_tensor.shape

        # 1. 计算理论亚像素偏移量
        math_center_hr = (self.scale - 1) / 2.0
        offset_hr = math_center_hr - self.phase
        offset_lr = offset_hr / self.scale  

        # 2. 构建归一化的目标网格 [-1, 1]
        w_coords = -1 + (2 * torch.arange(W).float() + 1) / W
        h_coords = -1 + (2 * torch.arange(H).float() + 1) / H

        # 3. 施加亚像素平移 (FIB-SEM 中 H 维度代表各向异性的 Z 轴)
        shift_h = h_coords + offset_lr * (2.0 / H)

        # 4. 组合为 2D 采样网格
        grid_h, grid_w = torch.meshgrid(shift_h, w_coords, indexing='ij')

        # F.grid_sample 要求的格式是 [B, H, W, 2], 坐标轴顺序为 (x, y) = (W, H)
        grid = torch.stack([grid_w, grid_h], dim=-1).unsqueeze(0)  # [1, H, W, 2]
        img_tensor_batch = img_tensor.unsqueeze(0)  # [1, 1, H, W]

        # 5. 执行双线性重采样 (Bilinear Resampling)
        mimic_tensor = F.grid_sample(img_tensor_batch, grid, mode='bilinear', 
                                     padding_mode='reflection', align_corners=False)
        
        return mimic_tensor.squeeze(0)  # [1, H, W]

    def __getitem__(self, idx):
        # 切片提取
        if self.direction == 'xz':
            x = self.image[:, idx % self.length, :]
        elif self.direction == 'yz':
            x = self.image[:, :, idx % self.length]
        else:
            x = self.image[idx % self.length]

        h, w = x.shape
        
        # 归一化并转为张量
        if x.max() > 255.0:
            x_float = x.astype(np.float32) / 65535.0
        else:
            x_float = x.astype(np.float32) / 255.0
            
        inp_tensor = torch.from_numpy(x_float).unsqueeze(0) # [1, h, w]

        # ✨ 核心介入：如果是 xz 或 yz 切片，且开启了退化模拟，则执行亚像素平移
        # (注：xy 切片本身不包含 Z 轴深度信息，因此不需要在平面内强行平移)
        if self.mimic_artificial and self.direction in ['xz', 'yz']:
            inp_tensor = self.mimic_artificial_lr_2d(inp_tensor)

        # 后续的坐标生成保持完全原样
        # 因为 inp_tensor 已经被强制平移到了纯数学的“面积中心”，
        # 完美适配 make_coord 默认的中心对齐生成逻辑。
        h_hr = round(h * self.scale)
        coord = make_coord((h_hr, w))
        cell = torch.ones_like(coord)

        cell[:, 0] *= 2 / h_hr
        cell[:, 1] *= 2 / w

        return {
            'inp': inp_tensor,
            'coord': coord,
            'cell': cell,
            'shape': [h_hr, w]
        }

@register('paired-image-folders')
class PairedImageFolders(Dataset):
    def __init__(self, root_path_1, root_path_2, rank=0, ngpu=1, **kwargs):
        self.dataset_1 = ImageFolder(root_path_1, rank=rank, ngpu=ngpu, **kwargs)
        self.dataset_2 = ImageFolder(root_path_2, rank=rank, ngpu=ngpu, **kwargs)

    def __len__(self):
        return len(self.dataset_1)

    def __getitem__(self, idx):
        return self.dataset_1[idx], self.dataset_2[idx]


# @register('orthogonal-volume')
# class OrthogonalVolume(Dataset):
#     def __init__(self, root_path, first_k=None, repeat=1, rank=0, ngpu=1):
#         self.repeat = repeat
#         self.slices = [] # 用来存放切出来的 XZ 和 YZ 二维侧面切片

#         print(f"🔥 正在启动有监督模式！读取 15步长 GT 文件夹: {root_path}")
#         if os.path.isdir(root_path):
#             for fname in sorted(os.listdir(root_path)):
#                 if fname.endswith('.tif') or fname.endswith('.tiff'):
#                     vol_path = os.path.join(root_path, fname)
#                     vol = io.imread(vol_path) # 读取 15 步长的 3D GT矩阵
                    
#                     # 1. 沿着 Y 轴切片，提取所有的 XZ 侧面
#                     for y in range(vol.shape[1]):
#                         self.slices.append(vol[:, y, :])
                        
#                     # 2. 沿着 X 轴切片，提取所有的 YZ 侧面
#                     for x in range(vol.shape[2]):
#                         self.slices.append(vol[:, :, x])
                        
#                     print(f"已处理 GT 样本 {fname}, 提取 XZ/YZ 切片完成。")
#         else:
#             # 兼容单文件
#             vol = io.imread(root_path)
#             for y in range(vol.shape[1]):
#                 self.slices.append(vol[:, y, :])
#             for x in range(vol.shape[2]):
#                 self.slices.append(vol[:, :, x])

#         self.length = len(self.slices)
#         print(f"✅ 所有 GT 样本加载完毕，共计 {self.length} 张正交切片参与真实的 Z 轴有监督训练。")

#         if first_k is not None:
#             self.slices = self.slices[:first_k]
#             self.length = len(self.slices)

#     def __len__(self):
#         return self.length * self.repeat

#     def __getitem__(self, idx):
#         x = self.slices[idx % self.length]
#         #return transforms.ToTensor()(Image.fromarray(x, mode='L'))
        
#         x_float = x.astype(np.float32) / 65535.0
#         return torch.from_numpy(x_float).unsqueeze(0)


"""@register('image-mask-volume')
class ImageMaskVolume(Dataset):
    # 增加 mask_path 参数
    def __init__(self, root_path, mask_path=None, first_k=None, repeat=1, rank=0, ngpu=1):
        self.repeat = repeat
        self.slices = []
        self.masks = [] # 用于存放分割切片
        self.has_mask = mask_path is not None

        print(f"Loading SEM images from: {root_path}")
        if self.has_mask:
            print(f"Loading Segmentation masks from: {mask_path}")

        if os.path.isdir(root_path):
            for fname in sorted(os.listdir(root_path)):
                if fname.endswith('.tif') or fname.endswith('.tiff'):
                    # 1. 读入 SEM 图像
                    vol = io.imread(os.path.join(root_path, fname))
                    for z in range(vol.shape[0]):
                        self.slices.append(vol[z])
                    
                    # 2. 如果提供了 mask 路径，读入同名 mask 文件
                    if self.has_mask:
                        mask_file = os.path.join(mask_path, fname)
                        if os.path.exists(mask_file):
                            mask_vol = io.imread(mask_file)
                            for z in range(mask_vol.shape[0]):
                                self.masks.append(mask_vol[z])
                        else:
                            raise FileNotFoundError(f"Missing mask file: {mask_file}")

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 1. 处理 16-bit SEM 图像 (归一化到 0~1)
        x = self.slices[idx % self.length]
        x_float = x.astype(np.float32) / 65535.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0) # shape: (1, H, W)
        
        ret = {'img': img_tensor}

        # 2. 处理 分割 Mask
        if self.has_mask:
            m = self.masks[idx % self.length]
            # 假设 mask 原本是 0 和 1 (或 0 和 65535)，这里统一步骤二值化为 0.0 和 1.0
            m_float = (m > 0).astype(np.float32) 
            mask_tensor = torch.from_numpy(m_float).unsqueeze(0)
            ret['mask'] = mask_tensor
            
        return ret"""

@register('orthogonal-volume-mask')
class OrthogonalVolumeWithMask(Dataset):
    def __init__(self, root_path, mask_path, first_k=None, repeat=1, rank=0, ngpu=1):
        self.repeat = repeat
        self.slices = []
        self.masks = []

        print(f"🔥 [多样本正交模式] 正在从文件夹加载 SEM: {root_path}")
        print(f"🔥 [多样本正交模式] 正在从文件夹加载 Mask: {mask_path}")

        if os.path.isdir(root_path):
            # 遍历文件夹中所有的 tif 文件
            fnames = sorted([f for f in os.listdir(root_path) if f.endswith('.tif') or f.endswith('.tiff')])
            
            for fname in fnames:
                # 1. 读入 SEM 体积
                vol_path = os.path.join(root_path, fname)
                vol = io.imread(vol_path)
                
                # 2. 读入对应的 Mask 体积
                m_path = os.path.join(mask_path, fname)
                if not os.path.exists(m_path):
                    raise FileNotFoundError(f"找不到对应的 Mask 文件: {m_path}")
                mask_vol = io.imread(m_path)
                
                assert vol.shape == mask_vol.shape, f"文件 {fname} 的 SEM 和 Mask 尺寸不匹配！"

                # --- 核心：对当前体积进行正交切片提取 ---
                # 假设体积维度为 (Z, Y, X)
                
                # 提取 XZ 侧面 (沿着 Y 轴切)
                for y in range(vol.shape[1]):
                    self.slices.append(vol[:, y, :])
                    self.masks.append(mask_vol[:, y, :])
                    
                # 提取 YZ 侧面 (沿着 X 轴切)
                for x in range(vol.shape[2]):
                    self.slices.append(vol[:, :, x])
                    self.masks.append(mask_vol[:, :, x])
                
                print(f"已完成样本 {fname} 的正交分解，当前总切片数: {len(self.slices)}")

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            self.masks = self.masks[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 1. 处理 16-bit SEM 图像 (归一化到 0~1)
        x = self.slices[idx % self.length]
        x_float = x.astype(np.float32) / 65535.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0) # (1, H, W)
        
        # 2. 处理 分割 Mask (二值化)
        m = self.masks[idx % self.length]
        m_float = (m > 0).astype(np.float32) 
        mask_tensor = torch.from_numpy(m_float).unsqueeze(0) # (1, H, W)
            
        return {'img': img_tensor, 'mask': mask_tensor}


import random

@register('dynamic-orthogonal-60')
class DynamicOrthogonalVolume60(Dataset):
    def __init__(self, root_path, mask_path, first_k=None, repeat=1, rank=0, ngpu=1):
        self.repeat = repeat
        self.vols = []
        self.masks = []

        print(f"⚡ [极速动态正交] 正在将 60 步长数据载入内存池: {root_path}")
        
        if os.path.isdir(root_path):
            fnames = sorted([f for f in os.listdir(root_path) if f.endswith('.tif') or f.endswith('.tiff')])
            for fname in fnames:
                # 1. 直接将整个 3D 体数据加载到内存中
                vol = io.imread(os.path.join(root_path, fname))
                mask_vol = io.imread(os.path.join(mask_path, fname))
                
                assert vol.shape == mask_vol.shape, f"尺寸不匹配: {fname}"
                self.vols.append(vol)
                self.masks.append(mask_vol)
                print(f"✅ 载入体积: {fname}, 尺寸: {vol.shape}")

        # 2. 虚拟数据集长度：假设每个体积能在 3 个方向上切出 Z+Y+X 张不同的切片
        self.length = sum([v.shape[0] + v.shape[1] + v.shape[2] for v in self.vols])
        if first_k is not None:
            self.length = min(self.length, first_k)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 1. 随机挑一个 3D 样本
        vol_idx = random.randint(0, len(self.vols) - 1)
        vol = self.vols[vol_idx]
        mask_vol = self.masks[vol_idx]

        Z, Y, X = vol.shape

        # 2. 🎲 核心魔法：动态随机切面 (33% 概率切各个方向)
        plane = random.randint(0, 2)

        if plane == 0: # XY 平面 (水平切)
            z = random.randint(0, Z - 1)
            img = vol[z, :, :]
            mask = mask_vol[z, :, :]
        elif plane == 1: # XZ 平面 (侧面切)
            y = random.randint(0, Y - 1)
            img = vol[:, y, :]
            mask = mask_vol[:, y, :]
        else: # YZ 平面 (正面切)
            x = random.randint(0, X - 1)
            img = vol[:, :, x]
            mask = mask_vol[:, :, x]

        # 3. 归一化转 Tensor
        x_float = img.astype(np.float32) / 65535.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0)

        m_float = (mask > 0).astype(np.float32)
        mask_tensor = torch.from_numpy(m_float).unsqueeze(0)

        return {'img': img_tensor, 'mask': mask_tensor}


@register('fast-orthogonal-60')
class FastOrthogonalVolume60(Dataset):
    def __init__(self, root_path, mask_path, first_k=None, repeat=1, rank=0, ngpu=1):
        self.repeat = repeat
        self.slices = []
        self.masks = []

        print(f"⚡ [极速连续化内存版] 正在将 60 步长数据预切片并压入内存池: {root_path}")
        
        if os.path.isdir(root_path):
            fnames = sorted([f for f in os.listdir(root_path) if f.endswith('.tif') or f.endswith('.tiff')])
            for fname in fnames:
                vol = io.imread(os.path.join(root_path, fname))
                mask_vol = io.imread(os.path.join(mask_path, fname))
                
                assert vol.shape == mask_vol.shape, f"尺寸不匹配: {fname}"

                Z, Y, X = vol.shape
                
                # --- ✨ 核心加速魔法：提前切片并强制内存连续 (ascontiguousarray) ✨ ---
                # 1. XY 平面 (原本就连续)
                for z in range(Z):
                    self.slices.append(np.ascontiguousarray(vol[z, :, :]))
                    self.masks.append(np.ascontiguousarray(mask_vol[z, :, :]))
                
                # 2. XZ 平面 (提取跳跃内存，重新打包为连续内存块)
                for y in range(Y):
                    self.slices.append(np.ascontiguousarray(vol[:, y, :]))
                    self.masks.append(np.ascontiguousarray(mask_vol[:, y, :]))
                    
                # 3. YZ 平面 (同上)
                for x in range(X):
                    self.slices.append(np.ascontiguousarray(vol[:, :, x]))
                    self.masks.append(np.ascontiguousarray(mask_vol[:, :, x]))
                # -----------------------------------------------------------------

                print(f"✅ 载入体积并完成内存连续化: {fname}, 切片总数: {Z+Y+X}")

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            self.masks = self.masks[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # O(1) 极速指针访问，没有任何循环和跳跃
        img = self.slices[idx % self.length]
        mask = self.masks[idx % self.length]

        # 归一化转 Tensor (因为 img 已经是内存连续的了，这里的 astype 速度极快)
        x_float = img.astype(np.float32) / 65535.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0)

        m_float = (mask > 0).astype(np.float32)
        mask_tensor = torch.from_numpy(m_float).unsqueeze(0)

        return {'img': img_tensor, 'mask': mask_tensor}

@register('paired-orthogonal-volume')
class PairedOrthogonalVolume(Dataset):
    def __init__(self, lr_path, hr_path, mask_path, scale_z=4, first_k=None, repeat=1, rank=0, ngpu=1, **kwargs):
        self.repeat = repeat
        self.lr_slices = []
        self.hr_slices = []
        self.mask_slices = []

        print(f"🔥 [各向异性配对] 正在载入成对的 3D 数据...")
        
        # --- ✨ 核心修复：分别读取并排序，无视具体文件名差异 ✨ ---
        lr_fnames = sorted([f for f in os.listdir(lr_path) if f.endswith(('.tif', '.tiff'))])
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        mask_fnames = sorted([f for f in os.listdir(mask_path) if f.endswith(('.tif', '.tiff'))])
        
        # 严格校验：确保三个文件夹里的文件数量是一致的
        assert len(lr_fnames) == len(hr_fnames) == len(mask_fnames), \
            f"文件数量不匹配！LR:{len(lr_fnames)}, HR:{len(hr_fnames)}, Mask:{len(mask_fnames)}"

        # 使用 zip 将它们按顺序一一配对
        for lr_fname, hr_fname, mask_fname in zip(lr_fnames, hr_fnames, mask_fnames):
            vol_lr = io.imread(os.path.join(lr_path, lr_fname))   # 60 步长
            vol_hr = io.imread(os.path.join(hr_path, hr_fname))   # 15 步长
            mask_hr = io.imread(os.path.join(mask_path, mask_fname)) # 15 步长 Mask
            
            Z_lr, Y, X = vol_lr.shape
            Z_hr, Y_hr, X_hr = vol_hr.shape
            
            assert Y == Y_hr and X == X_hr, f"文件 X/Y 维度不匹配: LR({lr_fname}) vs HR({hr_fname})"
            
            # --- ✨ 核心修复：自动容错截断，完美对齐 Z 轴 ✨ ---
            # 找到能同时满足 LR 和 HR 的最大安全长度 (向下取整)
            max_safe_lr_len = min(Z_lr, Z_hr // scale_z)
            
            # 切掉尾部无法被 4 整除的余数部分
            vol_lr = vol_lr[:max_safe_lr_len]
            vol_hr = vol_hr[:max_safe_lr_len * scale_z]
            mask_hr = mask_hr[:max_safe_lr_len * scale_z]
            
            # 重新获取完美对齐后的尺寸
            Z_lr = vol_lr.shape[0]
            Z_hr = vol_hr.shape[0]
            # ---------------------------------------------------

            # 1. 提取 XZ 平面
            for y in range(Y):
                self.lr_slices.append(np.ascontiguousarray(vol_lr[:, y, :]))
                self.hr_slices.append(np.ascontiguousarray(vol_hr[:, y, :]))
                self.mask_slices.append(np.ascontiguousarray(mask_hr[:, y, :]))
                
            # 2. 提取 YZ 平面
            for x in range(X):
                self.lr_slices.append(np.ascontiguousarray(vol_lr[:, :, x]))
                self.hr_slices.append(np.ascontiguousarray(vol_hr[:, :, x]))
                self.mask_slices.append(np.ascontiguousarray(mask_hr[:, :, x]))

            print(f"✅ 配对载入并对齐完成: LR({lr_fname})[{Z_lr}] <-> HR({hr_fname})[{Z_hr}]")

        self.length = len(self.lr_slices)
        if first_k is not None:
            self.length = min(self.length, first_k)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        idx = idx % self.length
        
        # 归一化并转 Tensor
        lr_tensor = torch.from_numpy(self.lr_slices[idx].astype(np.float32) / 65535.0).unsqueeze(0)
        hr_tensor = torch.from_numpy(self.hr_slices[idx].astype(np.float32) / 65535.0).unsqueeze(0)
        mask_tensor = torch.from_numpy((self.mask_slices[idx] > 0).astype(np.float32)).unsqueeze(0)

        return {
            'img_lr': lr_tensor,
            'img_hr': hr_tensor,
            'mask_hr': mask_tensor
        }


@register('image-mask-volume')
class ImageMaskVolume(Dataset):
    def __init__(self, root_path, mask_path=None, first_k=None, repeat=1, rank=0, ngpu=1, **kwargs):
        self.repeat = repeat
        self.slices = []
        self.masks = [] # 用于存放连续深度切片
        self.has_mask = mask_path is not None

        print(f"Loading SEM images from: {root_path}")
        if self.has_mask:
            print(f"Loading Continuous Depth maps from: {mask_path}")

        if os.path.isdir(root_path):
            # ✨ 核心修复 1：采用排序盲配机制，彻底解决 _input_60 等文件名后缀不一致导致的报错
            img_fnames = sorted([f for f in os.listdir(root_path) if f.endswith(('.tif', '.tiff'))])
            
            if self.has_mask:
                mask_fnames = sorted([f for f in os.listdir(mask_path) if f.endswith(('.tif', '.tiff'))])
                assert len(img_fnames) == len(mask_fnames), \
                    f"图片与深度图数量不匹配！Img:{len(img_fnames)}, Depth:{len(mask_fnames)}"
                
                # 像拉链一样按顺序配对读取
                for img_fname, mask_fname in zip(img_fnames, mask_fnames):
                    vol = io.imread(os.path.join(root_path, img_fname))
                    mask_vol = io.imread(os.path.join(mask_path, mask_fname))
                    
                    assert vol.shape[0] == mask_vol.shape[0], f"体积切片层数不匹配: {img_fname} vs {mask_fname}"
                    
                    for z in range(vol.shape[0]):
                        self.slices.append(vol[z])
                        self.masks.append(mask_vol[z])
            else:
                for fname in img_fnames:
                    vol = io.imread(os.path.join(root_path, fname))
                    for z in range(vol.shape[0]):
                        self.slices.append(vol[z])

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            if self.has_mask:
                self.masks = self.masks[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 1. 处理 16-bit SEM 图像 (归一化到 0~1)
        x = self.slices[idx % self.length]
        x_float = x.astype(np.float32) / 65535.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0) # shape: (1, H, W)
        
        ret = {'img': img_tensor}

        # 2. 处理连续深度图
        # if self.has_mask:
        #     m = self.masks[idx % self.length]
            
        #     # ✨ 核心修复 2：彻底斩断二值化枷锁！直接转换为 float32
        #     # 完整保留离线算好的精细物理深度层数数值 (如 0.0, 1.0, 4.0, 5.0, 8.0...)
        #     m_float = m.astype(np.float32) 
            
        #     mask_tensor = torch.from_numpy(m_float).unsqueeze(0)
        #     ret['mask'] = mask_tensor # 这里的 mask 键吐出去后，在 train_INR.py 中就会作为真实的 depth 监督
            #ret['mask'] = (mask_tensor * 15) / 65535.0

        # 2. 处理连续深度图 （需要处理mask的loss！！！）
        if self.has_mask:
            m = self.masks[idx % self.length]
            
            # --- ✨ 加入全局常数归一化 ✨ ---
            # 假设你的孔隙最大深度通常不会超过 200 层 (具体数值你可以根据你的 15步长 depth map 看一下)
            MAX_PHYSICAL_DEPTH = 200.0 
            
            # 转换为 float32 并除以全局最大值，强行将其缩放到接近 [0, 1] 的区间
            # 这里的归一化是绝对的物理比例！网络学到的是 "最大理论深度的百分比"
            m_float = m.astype(np.float32) / MAX_PHYSICAL_DEPTH
            
            mask_tensor = torch.from_numpy(m_float).unsqueeze(0)
            ret['mask'] = mask_tensor
            
        return ret

@register('paired-orthogonal-sdf-volume')
class PairedOrthogonalSDFVolume(Dataset):
    """
    终极物理路线：同步读取真实的 60nm(LR) 和 15nm(HR) 侧面切片，以及 15nm(SDF)。
    彻底解决各向异性退化问题。
    """
    def __init__(self, lr_path, hr_path, sdf_path, scale_z=4, max_sdf=50.0, first_k=None, repeat=1, rank=0, ngpu=1, **kwargs):
        self.repeat = repeat
        self.max_sdf = max_sdf
        self.lr_slices = []
        self.hr_slices = []
        self.sdf_slices = []

        print(f"🔥 [真实物理配对] 正在载入成对的 3D 数据...")
        
        lr_fnames = sorted([f for f in os.listdir(lr_path) if f.endswith(('.tif', '.tiff'))])
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
        assert len(lr_fnames) == len(hr_fnames) == len(sdf_fnames), "LR, HR, SDF 文件数量不匹配！"


        for lr_fname, hr_fname, sdf_fname in zip(lr_fnames, hr_fnames, sdf_fnames):
            vol_lr = io.imread(os.path.join(lr_path, lr_fname))   # 60 步长
            vol_hr = io.imread(os.path.join(hr_path, hr_fname))   # 15 步长
            # SDF 必须用 tifffile 读 Float32
            sdf_hr = tifffile.imread(os.path.join(sdf_path, sdf_fname)).astype(np.float32)
            
            Z_lr, Y, X = vol_lr.shape
            Z_hr, Y_hr, X_hr = vol_hr.shape
            
            # 自动容错截断，完美对齐 Z 轴 (考虑到可能多出一层)
            max_safe_lr_len = min(Z_lr, Z_hr // scale_z)
            
            vol_lr = vol_lr[:max_safe_lr_len]
            vol_hr = vol_hr[:max_safe_lr_len * scale_z]
            sdf_hr = sdf_hr[:max_safe_lr_len * scale_z]

            # --- 提取真实物理侧面切片 (XZ 和 YZ 面) ---
            # 1. 提取 XZ 平面
            for y in range(Y):
                self.lr_slices.append(np.ascontiguousarray(vol_lr[:, y, :]))
                self.hr_slices.append(np.ascontiguousarray(vol_hr[:, y, :]))
                self.sdf_slices.append(np.ascontiguousarray(sdf_hr[:, y, :]))
                
            # 2. 提取 YZ 平面
            for x in range(X):
                self.lr_slices.append(np.ascontiguousarray(vol_lr[:, :, x]))
                self.hr_slices.append(np.ascontiguousarray(vol_hr[:, :, x]))
                self.sdf_slices.append(np.ascontiguousarray(sdf_hr[:, :, x]))

        self.length = len(self.lr_slices)
        if first_k is not None:
            self.length = min(self.length, first_k)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        idx = idx % self.length
        
        # 归一化 LR 和 HR
        lr_tensor = torch.from_numpy(self.lr_slices[idx].astype(np.float32) / 65535.0).unsqueeze(0)
        hr_tensor = torch.from_numpy(self.hr_slices[idx].astype(np.float32) / 65535.0).unsqueeze(0)
        
        # SDF 绝对距离软缩放 (保留正负号和相对梯度)
        sdf_normalized = self.sdf_slices[idx] / self.max_sdf
        sdf_tensor = torch.from_numpy(sdf_normalized).unsqueeze(0)

        # 打包返回
        return {
            'img_lr': lr_tensor,      # 喂给网络的输入 (真实 60nm)
            'img_hr': hr_tensor,    # HR 监督信号 (真实 15nm)
            'mask_hr': sdf_tensor   # SDF 监督信号 (真实 15nm)
        }

@register('synthetic-orthogonal-slice')
class SyntheticOrthogonalSlice(Dataset):
    """
    XZ/YZ 补充实验 (消融实验) 专用数据集 - 严格控制变量版。
    采用预切分模式，__len__ 为真实的物理切片总数，完全依靠 batch_size 控制。
    """
    def __init__(self, hr_path, sdf_path, scale_z=4, max_sdf=1000.0, **kwargs):
        self.max_sdf = max_sdf
        self.scale_z = scale_z
        self.hr_slices = []
        self.sdf_slices = []

        print(f"🔬 [人工退化消融] 正在载入 15nm 体数据，并执行预切分...")
        
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
        for hr_fname, sdf_fname in zip(hr_fnames, sdf_fnames):
            vol_hr = io.imread(os.path.join(hr_path, hr_fname))
            sdf_hr = tifffile.imread(os.path.join(sdf_path, sdf_fname)).astype(np.float32)
            
            Z_hr, Y_hr, X_hr = vol_hr.shape
            
            vol_hr_tensor = torch.from_numpy(vol_hr.astype(np.float32) / 65535.0)
            vol_sdf_tensor = torch.from_numpy(sdf_hr / self.max_sdf)

            # 1. 遍历真实的 Y 轴，切出所有的 XZ 面
            for y in range(Y_hr):
                # 切出来的切片形状为 (Z_hr, X_hr)
                self.hr_slices.append(vol_hr_tensor[:, y, :])
                self.sdf_slices.append(vol_sdf_tensor[:, y, :])

            # 2. 遍历真实的 X 轴，切出所有的 YZ 面
            for x in range(X_hr):
                # 切出来的切片形状为 (Z_hr, Y_hr)
                self.hr_slices.append(vol_hr_tensor[:, :, x])
                self.sdf_slices.append(vol_sdf_tensor[:, :, x])

        print(f"✅ 切分完成！共提取到 {len(self.hr_slices)} 张高精度断层切片。")

    def __len__(self):
        # 真实长度，由 DataLoader 配合 batch_size 正常遍历
        return len(self.hr_slices)

    def __getitem__(self, idx):
        hr_img = self.hr_slices[idx]
        hr_sdf = self.sdf_slices[idx]

        return {
            'img_hr': hr_img,
            'mask_hr': hr_sdf,
            'scale_z': self.scale_z
        }

@register('synthetic-orthogonal-volume')
class SyntheticOrthogonalVolume(Dataset):
    """
    仅加载 15nm HR 体数据，动态切出 XZ 和 YZ 侧面，供 Wrapper 伪造人工断层。
    """
    def __init__(self, hr_path, sdf_path, max_sdf=1000.0, patches_per_epoch=20000, **kwargs):
        self.patches_per_epoch = patches_per_epoch
        self.max_sdf = max_sdf
        self.hr_volumes = []
        self.sdf_volumes = []
        
        print(f"📦 [人工退化消融实验] 正在仅载入 HR 体数据...")
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
        for hr_fname, sdf_fname in zip(hr_fnames, sdf_fnames):
            vol_hr = io.imread(os.path.join(hr_path, hr_fname))
            sdf_hr = tifffile.imread(os.path.join(sdf_path, sdf_fname)).astype(np.float32)
            
            # 转为 Tensor 备用
            self.hr_volumes.append(torch.from_numpy(vol_hr.astype(np.float32) / 65535.0))
            self.sdf_volumes.append(torch.from_numpy(sdf_hr / self.max_sdf))
        
        self.num_vols = len(self.hr_volumes)

    def __len__(self):
        return self.patches_per_epoch

    def __getitem__(self, idx):
        vol_idx = random.randint(0, self.num_vols - 1)
        vol_hr = self.hr_volumes[vol_idx]
        vol_sdf = self.sdf_volumes[vol_idx]
        
        Z, Y, X = vol_hr.shape
        
        # 🎲 随机抽取侧面
        plane_choice = random.random()
        if plane_choice < 0.5:
            # XZ 面 (第一维高度为 Z，第二维宽度为 X)
            y_idx = random.randint(0, Y - 1)
            img_hr = vol_hr[:, y_idx, :]
            mask_hr = vol_sdf[:, y_idx, :]
        else:
            # YZ 面 (第一维高度为 Z，第二维宽度为 Y)
            x_idx = random.randint(0, X - 1)
            img_hr = vol_hr[:, :, x_idx]
            mask_hr = vol_sdf[:, :, x_idx]
            
        return {
            'img_hr': img_hr,
            'mask_hr': mask_hr
        }

@register('paired-orthogonal-val-slice')
class PairedOrthogonalValidationSlice(Dataset):
    """
    真实物理断层 XZ/YZ 专属验证集 - 稀疏采样加速版。
    """
    # 🌟 新增了一个 val_samples_per_vol 参数，默认每个维度抽 20 张
    def __init__(self, lr_path, hr_path, sdf_path, scale_z=4, max_sdf=1000.0, val_samples_per_vol=20, **kwargs):
        self.max_sdf = max_sdf
        self.scale_z = scale_z
        self.lr_slices = []
        self.hr_slices = []
        self.sdf_slices = []

        print(f"🔬 [验证集] 正在载入多尺度体数据，每个 Volume 每个正交面提取 {val_samples_per_vol} 张切片...")
        
        lr_fnames = sorted([f for f in os.listdir(lr_path) if f.endswith(('.tif', '.tiff'))])
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
        for lr_f, hr_f, sdf_f in zip(lr_fnames, hr_fnames, sdf_fnames):
            vol_lr = io.imread(os.path.join(lr_path, lr_f)).astype(np.float32)
            vol_hr = io.imread(os.path.join(hr_path, hr_f)).astype(np.float32)
            vol_sdf = tifffile.imread(os.path.join(sdf_path, sdf_f)).astype(np.float32)
            
            vol_lr_t = torch.from_numpy(vol_lr / 65535.0)
            vol_hr_t = torch.from_numpy(vol_hr / 65535.0)
            vol_sdf_t = torch.from_numpy(vol_sdf / self.max_sdf)
            
            _, Y_lr, X_lr = vol_lr_t.shape
            
            # 🌟 核心提速逻辑：计算均匀采样的步长
            step_y = max(1, Y_lr // val_samples_per_vol)
            step_x = max(1, X_lr // val_samples_per_vol)
            
            # 1. 均匀跳跃抽取 XZ 面
            for y in range(0, Y_lr, step_y):
                self.lr_slices.append(vol_lr_t[:, y, :])
                self.hr_slices.append(vol_hr_t[:, y, :])
                self.sdf_slices.append(vol_sdf_t[:, y, :])
                
            # 2. 均匀跳跃抽取 YZ 面
            for x in range(0, X_lr, step_x):
                self.lr_slices.append(vol_lr_t[:, :, x])
                self.hr_slices.append(vol_hr_t[:, :, x])
                self.sdf_slices.append(vol_sdf_t[:, :, x])

        print(f"✅ 验证集切分完成！精简后共提取到 {len(self.lr_slices)} 张物理正交断层。")

    # __len__ 和 __getitem__ 保持完全不变
    def __len__(self):
        return len(self.lr_slices)

    def __getitem__(self, idx):
        return {
            'lr': self.lr_slices[idx],
            'hr': self.hr_slices[idx],
            'sdf': self.sdf_slices[idx]
        }

@register('val-orthogonal-volume-simple')
class ValOrthogonalVolumeSimple(Dataset):
    def __init__(self, lr_path, hr_path, sdf_path, scale_z=4, max_sdf=1000.0, val_size=50, **kwargs):
        self.val_size = val_size
        self.max_sdf = max_sdf
        self.scale_z = scale_z # 记录缩放倍数
        
        self.vols_lr = []
        self.vols_hr = []
        self.vols_sdf = []

        print("🔬 [极简验证集] 正在载入 3D 体素...")
        
        lr_fnames = sorted([f for f in os.listdir(lr_path) if f.endswith(('.tif', '.tiff'))])
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
        for lr_f, hr_f, sdf_f in zip(lr_fnames, hr_fnames, sdf_fnames):
            self.vols_lr.append(io.imread(os.path.join(lr_path, lr_f)).astype(np.float32) / 65535.0)
            self.vols_hr.append(io.imread(os.path.join(hr_path, hr_f)).astype(np.float32) / 65535.0)
            self.vols_sdf.append(tifffile.imread(os.path.join(sdf_path, sdf_f)).astype(np.float32) / self.max_sdf)

        print(f"✅ 载入完成！每次验证将动态抽取 {self.val_size} 张 XZ/YZ 切片。")

    def __len__(self):
        return self.val_size

    def __getitem__(self, idx):
        # 固定随机种子确保每个 epoch 抽取相同的切片
        np.random.seed(idx)
        
        vol_idx = idx % len(self.vols_lr)
        vol_lr = self.vols_lr[vol_idx]
        vol_hr = self.vols_hr[vol_idx]
        vol_sdf = self.vols_sdf[vol_idx]
        
        _, Y_lr, X_lr = vol_lr.shape
        
        plane_type = np.random.choice(['XZ', 'YZ'])
        if plane_type == 'XZ':
            y = np.random.randint(0, Y_lr)
            lr_img = vol_lr[:, y, :]
            hr_img = vol_hr[:, y, :]
            sdf_img = vol_sdf[:, y, :]
        else:
            x = np.random.randint(0, X_lr)
            lr_img = vol_lr[:, :, x]
            hr_img = vol_hr[:, :, x]
            sdf_img = vol_sdf[:, :, x]
            
        return {
            'lr': torch.from_numpy(lr_img),
            'hr': torch.from_numpy(hr_img),
            'sdf': torch.from_numpy(sdf_img),
            'scale_z': self.scale_z  # 🌟 传给 Wrapper
        }

# @register('paired-volume-3d')
# class PairedVolume3D(Dataset):
#     """
#     3D 升维版：同步读取真实的 60nm(LR) 和 15nm(HR) 完整体数据，以及 15nm(SDF)。
#     彻底抛弃 2D 切片，为真正的 3D 坐标网络提供体素数据。
#     """
#     def __init__(self, lr_path, hr_path, sdf_path, scale_z=4, max_sdf=50.0, first_k=None, repeat=1, **kwargs):
#         self.repeat = repeat
#         self.max_sdf = max_sdf
#         self.scale_z = scale_z
#         self.lr_volumes = []
#         self.hr_volumes = []
#         self.sdf_volumes = []

#         print(f"🔥 [真实物理配对-3D] 正在载入成对的三维体数据...")
        
#         lr_fnames = sorted([f for f in os.listdir(lr_path) if f.endswith(('.tif', '.tiff'))])
#         hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
#         sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
#         assert len(lr_fnames) == len(hr_fnames) == len(sdf_fnames), "LR, HR, SDF 文件数量不匹配！"

#         for lr_fname, hr_fname, sdf_fname in zip(lr_fnames, hr_fnames, sdf_fnames):
#             # 读取 3D 体素数据 (Z, Y, X)
#             vol_lr = io.imread(os.path.join(lr_path, lr_fname))
#             vol_hr = io.imread(os.path.join(hr_path, hr_fname))
#             sdf_hr = tifffile.imread(os.path.join(sdf_path, sdf_fname)).astype(np.float32)
            
#             Z_lr = vol_lr.shape[0]
#             Z_hr = vol_hr.shape[0]
            
#             # 自动容错截断，完美对齐 Z 轴物理深度
#             max_safe_lr_len = min(Z_lr, Z_hr // self.scale_z)
            
#             vol_lr = vol_lr[:max_safe_lr_len]
#             vol_hr = vol_hr[:max_safe_lr_len * self.scale_z]
#             sdf_hr = sdf_hr[:max_safe_lr_len * self.scale_z]

#             # 预先归一化并转为 Tensor (增加 Channel 维度 -> 1, Z, Y, X)
#             lr_tensor = torch.from_numpy(vol_lr.astype(np.float32) / 65535.0).unsqueeze(0)
#             hr_tensor = torch.from_numpy(vol_hr.astype(np.float32) / 65535.0).unsqueeze(0)
#             sdf_tensor = torch.from_numpy(sdf_hr / self.max_sdf).unsqueeze(0)

#             self.lr_volumes.append(lr_tensor)
#             self.hr_volumes.append(hr_tensor)
#             self.sdf_volumes.append(sdf_tensor)

#         self.length = len(self.lr_volumes)
#         if first_k is not None:
#             self.length = min(self.length, first_k)
#             self.lr_volumes = self.lr_volumes[:self.length]
#             self.hr_volumes = self.hr_volumes[:self.length]
#             self.sdf_volumes = self.sdf_volumes[:self.length]

#         print(f"✅ 3D 体数据加载完成，共载入 {self.length} 个配对 Volume。")

#     def __len__(self):
#         return self.length * self.repeat

#     def __getitem__(self, idx):
#         idx = idx % self.length
#         return {
#             'img_lr': self.lr_volumes[idx],    # (1, Z_lr, Y, X)
#             'img_hr': self.hr_volumes[idx],    # (1, Z_hr, Y, X)
#             'mask_hr': self.sdf_volumes[idx]   # (1, Z_hr, Y, X)
#         }

@register('paired-volume-3d')
class PairedVolume3D(Dataset):
    """
    3D 升维版：同步读取真实配对的 3D 体数据。
    采用“Patch 采样驱动”模式，彻底解耦物理文件数量与 Epoch 长度。
    """
    def __init__(self, lr_path, hr_path, sdf_path, scale_z=4, max_sdf=50.0, patches_per_epoch=1000, **kwargs):
        # 🌟 核心：我们不再使用 repeat，而是直接定义一个 Epoch 要切多少个 Patch
        self.patches_per_epoch = patches_per_epoch
        self.max_sdf = max_sdf
        self.scale_z = scale_z
        self.lr_volumes = []
        self.hr_volumes = []
        self.sdf_volumes = []

        print(f"🔥 [真实物理配对-3D] 正在载入成对的三维体数据...")
        
        lr_fnames = sorted([f for f in os.listdir(lr_path) if f.endswith(('.tif', '.tiff'))])
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
        assert len(lr_fnames) == len(hr_fnames) == len(sdf_fnames), "LR, HR, SDF 文件数量不匹配！"

        for lr_fname, hr_fname, sdf_fname in zip(lr_fnames, hr_fnames, sdf_fnames):
            vol_lr = io.imread(os.path.join(lr_path, lr_fname))
            vol_hr = io.imread(os.path.join(hr_path, hr_fname))
            sdf_hr = tifffile.imread(os.path.join(sdf_path, sdf_fname)).astype(np.float32)
            
            Z_lr = vol_lr.shape[0]
            Z_hr = vol_hr.shape[0]
            
            max_safe_lr_len = min(Z_lr, Z_hr // self.scale_z)
            
            vol_lr = vol_lr[:max_safe_lr_len]
            vol_hr = vol_hr[:max_safe_lr_len * self.scale_z]
            sdf_hr = sdf_hr[:max_safe_lr_len * self.scale_z]

            lr_tensor = torch.from_numpy(vol_lr.astype(np.float32) / 65535.0).unsqueeze(0)
            hr_tensor = torch.from_numpy(vol_hr.astype(np.float32) / 65535.0).unsqueeze(0)
            sdf_tensor = torch.from_numpy(sdf_hr / self.max_sdf).unsqueeze(0)

            self.lr_volumes.append(lr_tensor)
            self.hr_volumes.append(hr_tensor)
            self.sdf_volumes.append(sdf_tensor)

        self.num_physical_volumes = len(self.lr_volumes)
        print(f"✅ 物理体数据加载完成，共载入 {self.num_physical_volumes} 个配对 Volume。")
        print(f"🎯 训练策略：每个 Epoch 将随机抽取 {self.patches_per_epoch} 个 3D Patch。")

    def __len__(self):
        # 🌟 核心：数据集的长度就是 Patch 的数量，与底层有几个 tif 文件完全无关！
        return self.patches_per_epoch

    def __getitem__(self, idx):
        # 🌟 每次请求 Patch 时，随机挑一个物理体数据供 Wrapper 去裁剪
        vol_idx = random.randint(0, self.num_physical_volumes - 1)
        
        return {
            'img_lr': self.lr_volumes[vol_idx],
            'img_hr': self.hr_volumes[vol_idx],
            'mask_hr': self.sdf_volumes[vol_idx]
        }

@register('paired-volume-2.5d')
class Paired25DVolume(Dataset):
    """
    2.5D 相邻切片插值框架。
    每次返回物理空间上相邻的两张 LR 切片，以及它们中间任意一层真实的 HR & SDF 切片。
    """
    def __init__(self, lr_path, hr_path, sdf_path, scale_z=4, max_sdf=1000.0, patches_per_epoch=20000, **kwargs):
        self.patches_per_epoch = patches_per_epoch
        self.max_sdf = max_sdf
        self.scale_z = scale_z
        self.lr_volumes = []
        self.hr_volumes = []
        self.sdf_volumes = []

        print(f"🔥 [2.5D 切片插值] 正在载入体数据...")
        
        lr_fnames = sorted([f for f in os.listdir(lr_path) if f.endswith(('.tif', '.tiff'))])
        hr_fnames = sorted([f for f in os.listdir(hr_path) if f.endswith(('.tif', '.tiff'))])
        sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
        
        for lr_fname, hr_fname, sdf_fname in zip(lr_fnames, hr_fnames, sdf_fnames):
            vol_lr = io.imread(os.path.join(lr_path, lr_fname))
            vol_hr = io.imread(os.path.join(hr_path, hr_fname))
            sdf_hr = tifffile.imread(os.path.join(sdf_path, sdf_fname)).astype(np.float32)
            
            Z_lr = vol_lr.shape[0]
            Z_hr = vol_hr.shape[0]
            
            # 对齐物理深度
            max_safe_lr_len = min(Z_lr, Z_hr // self.scale_z)
            
            vol_lr = vol_lr[:max_safe_lr_len]
            vol_hr = vol_hr[:max_safe_lr_len * self.scale_z]
            sdf_hr = sdf_hr[:max_safe_lr_len * self.scale_z]

            # 转换为 Tensor，注意此时形状为 (Z, Y, X)，我们不需要像 3D 那样增加 Channel 维度
            self.lr_volumes.append(torch.from_numpy(vol_lr.astype(np.float32) / 65535.0))
            self.hr_volumes.append(torch.from_numpy(vol_hr.astype(np.float32) / 65535.0))
            self.sdf_volumes.append(torch.from_numpy(sdf_hr / self.max_sdf))

        self.num_physical_volumes = len(self.lr_volumes)

    def __len__(self):
        return self.patches_per_epoch

    def __getitem__(self, idx):
        # 1. 随机挑选一个物理体素 Volume
        vol_idx = random.randint(0, self.num_physical_volumes - 1)
        vol_lr = self.lr_volumes[vol_idx]
        vol_hr = self.hr_volumes[vol_idx]
        vol_sdf = self.sdf_volumes[vol_idx]

        Z_lr = vol_lr.shape[0]

        # 2. 随机挑选一个 LR 的起始切片索引 (注意边界，确保 z_lr + 1 存在)
        z_lr = random.randint(0, Z_lr - 2)
        
        # 3. 提取相邻的两张 LR 切片 (0nm 和 60nm 处)
        img_lr_0 = vol_lr[z_lr, :, :]    # (Y, X)
        img_lr_1 = vol_lr[z_lr + 1, :, :]  # (Y, X)

        # 4. 在这两张 LR 之间，随机抽取一层 HR 作为目标 (例如 k = 0, 1, 2, 3)
        k = random.randint(0, self.scale_z - 1)
        z_hr_target = z_lr * self.scale_z + k
        
        img_hr_target = vol_hr[z_hr_target, :, :]    # (Y, X)
        sdf_hr_target = vol_sdf[z_hr_target, :, :]   # (Y, X)

        return {
            'img_lr_0': img_lr_0,
            'img_lr_1': img_lr_1,
            'img_hr': img_hr_target,
            'mask_hr': sdf_hr_target,
            'k_offset': k,              # 传递相对深度偏移量，供 Wrapper 计算坐标
            'scale_z': self.scale_z     # 透传缩放因子
        }

@register('image-sdf-volume')
class ImageSDFVolume(Dataset):
    """
    支持读取 3D 物理体数据，并逐层拆解为 2D 切片的 SDF 读取器
    """
    def __init__(self, root_path, sdf_path, max_sdf=1100.0, first_k=None, repeat=1, **kwargs):
        super().__init__()
        self.repeat = repeat
        self.slices = []
        self.sdfs = []
        self.max_sdf = max_sdf
        
        print(f"📥 正在加载 SEM 体数据: {root_path}")
        print(f"📥 正在加载 SDF 体数据: {sdf_path}")

        if os.path.isdir(root_path):
            img_fnames = sorted([f for f in os.listdir(root_path) if f.endswith(('.tif', '.tiff'))])
            sdf_fnames = sorted([f for f in os.listdir(sdf_path) if f.endswith(('.tif', '.tiff'))])
            
            assert len(img_fnames) == len(sdf_fnames), "图片与SDF文件数量不匹配！"
            
            import tifffile # 必须使用 tifffile 读取负数和浮点数
            for img_fname, sdf_fname in zip(img_fnames, sdf_fnames):
                vol = io.imread(os.path.join(root_path, img_fname))
                # 强制转化为 float32
                sdf_vol = tifffile.imread(os.path.join(sdf_path, sdf_fname)).astype(np.float32)
                
                assert vol.shape[0] == sdf_vol.shape[0], f"体积切片层数不一致: {img_fname}"
                
                # 逐层拆解为 2D 切片
                for z in range(vol.shape[0]):
                    self.slices.append(vol[z])
                    self.sdfs.append(sdf_vol[z])

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            self.sdfs = self.sdfs[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        x = self.slices[idx % self.length]
        s = self.sdfs[idx % self.length]

        # 1. 归一化灰度图
        if x.dtype == np.uint16:
            x_float = x.astype(np.float32) / 65535.0
        else:
            x_float = x.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0)
            
        # 2. 归一化 SDF
        sdf_normalized = s / self.max_sdf
        sdf_tensor = torch.from_numpy(sdf_normalized).unsqueeze(0)

        return {
            'img': img_tensor, 
            'mask': sdf_tensor # 依然使用 mask 键名，兼容下游的 wrapper
        }

#########################################################################################################################################################
@register('image-depth-normal')
class ImageDepthNormal(Dataset):
    def __init__(self, root_path, mask_path=None, normal_path=None, first_k=None, repeat=1, rank=0, ngpu=1, **kwargs):
        self.repeat = repeat
        self.slices = []
        self.masks = [] 
        self.normals = [] # ✨ 新增：用于存放连续法向量切片
        
        self.has_mask = mask_path is not None
        self.has_normal = normal_path is not None

        print(f"Loading SEM images from: {root_path}")
        if self.has_mask:
            print(f"Loading Continuous Depth maps from: {mask_path}")
        if self.has_normal:
            print(f"Loading Normal maps from: {normal_path}")

        if os.path.isdir(root_path):
            img_fnames = sorted([f for f in os.listdir(root_path) if f.endswith(('.tif', '.tiff'))])
            mask_fnames = sorted([f for f in os.listdir(mask_path) if f.endswith(('.tif', '.tiff'))]) if self.has_mask else []
            normal_fnames = sorted([f for f in os.listdir(normal_path) if f.endswith(('.tif', '.tiff'))]) if self.has_normal else []
            
            # 安全校验
            if self.has_mask: assert len(img_fnames) == len(mask_fnames), "Img与Depth数量不匹配！"
            if self.has_normal: assert len(img_fnames) == len(normal_fnames), "Img与Normal数量不匹配！"
                
            for i in range(len(img_fnames)):
                vol = io.imread(os.path.join(root_path, img_fnames[i]))
                mask_vol = io.imread(os.path.join(mask_path, mask_fnames[i])) if self.has_mask else None
                normal_vol = io.imread(os.path.join(normal_path, normal_fnames[i])) if self.has_normal else None
                
                for z in range(vol.shape[0]):
                    self.slices.append(vol[z])
                    if self.has_mask: self.masks.append(mask_vol[z])
                    if self.has_normal: self.normals.append(normal_vol[z])

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            if self.has_mask: self.masks = self.masks[:first_k]
            if self.has_normal: self.normals = self.normals[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 1. 处理图像 (1通道)
        x = self.slices[idx % self.length]
        x_float = x.astype(np.float32) / 65535.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0) 
        
        ret = {'img': img_tensor}

        # 2. 处理深度 (1通道)
        if self.has_mask:
            m = self.masks[idx % self.length]
            m_float = m.astype(np.float32) 
            ret['mask'] = torch.from_numpy(m_float).unsqueeze(0)
            
        # 3. ✨ 处理法向量 (3通道) ✨
        if self.has_normal:
            n = self.normals[idx % self.length] # Shape: (H, W, 3)
            # 将 [0, 255] 逆映射回严格的物理单位向量空间 [-1.0, 1.0]
            n_float = (n.astype(np.float32) / 255.0) * 2.0 - 1.0
            
            # 调整通道顺序，符合 PyTorch 习惯 (3, H, W)
            normal_tensor = torch.from_numpy(n_float).permute(2, 0, 1)
            ret['normal'] = normal_tensor

        return ret

@register('image-edge-mask-volume')
class ImageEdgeMaskVolume(Dataset):
    def __init__(self, root_path, edge_path, mask_path=None, first_k=None, repeat=1, rank=0, ngpu=1, **kwargs):
        self.repeat = repeat
        self.slices = []
        self.edges = []
        self.masks = [] 
        self.has_mask = mask_path is not None

        print(f"Loading SEM images from: {root_path}")
        print(f"Loading Edge maps from: {edge_path}")
        if self.has_mask:
            print(f"Loading Continuous Depth maps from: {mask_path}")

        if os.path.isdir(root_path):
            img_fnames = sorted([f for f in os.listdir(root_path) if f.endswith(('.tif', '.tiff'))])
            edge_fnames = sorted([f for f in os.listdir(edge_path) if f.endswith(('.tif', '.tiff'))])
            
            assert len(img_fnames) == len(edge_fnames), "Img与Edge文件夹内文件数量不匹配！"
            
            if self.has_mask:
                mask_fnames = sorted([f for f in os.listdir(mask_path) if f.endswith(('.tif', '.tiff'))])
                assert len(img_fnames) == len(mask_fnames), "Img与Depth文件夹内文件数量不匹配！"
                
            for i in range(len(img_fnames)):
                vol = io.imread(os.path.join(root_path, img_fnames[i]))
                edge_vol = io.imread(os.path.join(edge_path, edge_fnames[i]))
                mask_vol = io.imread(os.path.join(mask_path, mask_fnames[i])) if self.has_mask else None
                
                assert vol.shape == edge_vol.shape, f"原图和边缘图尺寸不匹配: {img_fnames[i]}"
                
                for z in range(vol.shape[0]):
                    self.slices.append(vol[z])
                    self.edges.append(edge_vol[z])
                    if self.has_mask: 
                        self.masks.append(mask_vol[z])

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            self.edges = self.edges[:first_k]
            if self.has_mask: self.masks = self.masks[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 1. 处理图像 (1通道)
        x = self.slices[idx % self.length]
        x_float = x.astype(np.float32) / 65535.0
        img_tensor = torch.from_numpy(x_float).unsqueeze(0) 
        
        # 2. 处理边缘图 (1通道)
        e = self.edges[idx % self.length]
        # 自动兼容 8-bit 和 16-bit 边缘图
        if e.dtype == np.uint8:
            e_float = e.astype(np.float32) / 255.0
        else:
            e_float = e.astype(np.float32) / 65535.0
        edge_tensor = torch.from_numpy(e_float).unsqueeze(0)
        
        ret = {'img': img_tensor, 'edge': edge_tensor}

        # 3. 处理连续深度真值 (1通道)
        if self.has_mask:
            m = self.masks[idx % self.length]
            # 保持之前的 100 层全局归一化策略
            MAX_PHYSICAL_DEPTH = 1.0 #100.0 
            m_float = m.astype(np.float32) / MAX_PHYSICAL_DEPTH
            ret['mask'] = torch.from_numpy(m_float).unsqueeze(0)

        return ret

@register('image-edge-test')
class ImageEdgeTest(Dataset):
    def __init__(self, root_path, edge_path, direction, scale, rank=0, ngpu=1):
        # 1. 同步读取完整 3D 原图和边缘图
        self.image = io.imread(root_path)
        self.edge = io.imread(edge_path)
        self.shape = self.image.shape
        self.direction = direction
        self.scale = scale

        assert self.image.shape == self.edge.shape, "原图和边缘图尺寸必须完全一致！"

        if direction not in ['xy', 'xz', 'yz']:
            raise ValueError("direction should be xz or yz or xy")

        if self.direction == 'xz':
            self.length = self.shape[1]
        elif self.direction == 'yz':
            self.length = self.shape[2]
        else:
            self.length = self.shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # 2. 同步切片提取
        if self.direction == 'xz':
            x = self.image[:, idx % self.length, :]
            e = self.edge[:, idx % self.length, :]
        elif self.direction == 'yz':
            x = self.image[:, :, idx % self.length]
            e = self.edge[:, :, idx % self.length]
        else:
            x = self.image[idx % self.length]
            e = self.edge[idx % self.length]

        h, w = x.shape
        h = round(h * self.scale)
        coord = make_coord((h, w))
        cell = torch.ones_like(coord)

        cell[:, 0] *= 2 / h
        cell[:, 1] *= 2 / w

        # 3. 分别归一化
        x_float = x.astype(np.float32) / 65535.0
        
        if e.dtype == np.uint8:
            e_float = e.astype(np.float32) / 255.0
        else:
            e_float = e.astype(np.float32) / 65535.0

        img_tensor = torch.from_numpy(x_float).unsqueeze(0)
        edge_tensor = torch.from_numpy(e_float).unsqueeze(0)

        # 4. 拼接为双通道张量 [2, H, W]
        inp_combined = torch.cat([img_tensor, edge_tensor], dim=0)

        return {
            'inp': inp_combined,
            'coord': coord,
            'cell': cell,
            'shape': [h, w]
        }

@register('edge-only-mask-volume')
class EdgeOnlyMaskVolume(Dataset):
    def __init__(self, edge_path, mask_path=None, first_k=None, repeat=1, rank=0, ngpu=1, **kwargs):
        self.repeat = repeat
        self.slices = []
        self.masks = [] 
        self.has_mask = mask_path is not None

        print(f"🔥 [纯几何消融实验] 正在加载纯边缘图作为唯一输入: {edge_path}")
        if self.has_mask:
            print(f"Loading Depth/Mask maps from: {mask_path}")

        if os.path.isdir(edge_path):
            edge_fnames = sorted([f for f in os.listdir(edge_path) if f.endswith(('.tif', '.tiff'))])
            
            if self.has_mask:
                mask_fnames = sorted([f for f in os.listdir(mask_path) if f.endswith(('.tif', '.tiff'))])
                assert len(edge_fnames) == len(mask_fnames), "边缘图与深度图数量不匹配！"
                
                for edge_fname, mask_fname in zip(edge_fnames, mask_fnames):
                    vol = io.imread(os.path.join(edge_path, edge_fname))
                    mask_vol = io.imread(os.path.join(mask_path, mask_fname))
                    
                    for z in range(vol.shape[0]):
                        self.slices.append(vol[z])
                        self.masks.append(mask_vol[z])
            else:
                for fname in edge_fnames:
                    vol = io.imread(os.path.join(edge_path, fname))
                    for z in range(vol.shape[0]):
                        self.slices.append(vol[z])

        self.length = len(self.slices)
        if first_k is not None:
            self.slices = self.slices[:first_k]
            if self.has_mask: self.masks = self.masks[:first_k]
            self.length = len(self.slices)

    def __len__(self):
        return self.length * self.repeat

    def __getitem__(self, idx):
        # 1. 偷梁换柱：将边缘图当作原始图像 (inp) 喂给网络
        x = self.slices[idx % self.length]
        
        # 兼容边缘图的各种位深 (uint8 或 uint16)
        if x.dtype == np.uint8:
            x_float = x.astype(np.float32) / 255.0
        else:
            x_float = x.astype(np.float32) / 65535.0
            
        edge_as_img_tensor = torch.from_numpy(x_float).unsqueeze(0) 
        
        # 将边缘图包装进 'img' 键中，这样 wrappers_v1 就会把它当原图处理
        ret = {'img': edge_as_img_tensor}

        # 2. 处理深度监督
        if self.has_mask:
            m = self.masks[idx % self.length]
            MAX_PHYSICAL_DEPTH = 1.0
            m_float = m.astype(np.float32) / MAX_PHYSICAL_DEPTH
            ret['mask'] = torch.from_numpy(m_float).unsqueeze(0)
            
        return ret


@register('single-lr-volume-3d')
class SingleLRVolume3D(Dataset):
    """专门用于【纯测试/推理阶段】读取单张 LR 3D 体数据"""
    def __init__(self, root_path, **kwargs):
        self.volumes = []
        print(f"🔎 [纯推理模式] 正在加载 LR 3D 体数据: {root_path}")
        
        fnames = sorted([f for f in os.listdir(root_path) if f.endswith(('.tif', '.tiff'))])
        for fname in fnames:
            vol = io.imread(os.path.join(root_path, fname))
            # 归一化并转为 (1, Z, Y, X)
            vol_t = torch.from_numpy(vol.astype(np.float32) / 65535.0).unsqueeze(0)
            self.volumes.append(vol_t)
            
        self.length = len(self.volumes)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return {'img': self.volumes[idx]}