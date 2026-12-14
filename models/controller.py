import pdb

import torch
import torch.nn as nn

import models
from models import register
from utils import wave, make_coord
from datasets import degrade


@register('models')
class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # model
        spec = config['model']
        self.encoder = models.make(spec['degrade'], load_sd=spec['path'], freeze=True, key='degrade').to(self.device)
        self.SR = models.make(spec['SR']).to(self.device)


        # if config.get('data_norm') is None:
        #     config['data_norm'] = {
        #         'inp': {'sub': [0], 'div': [1]},
        #         'gt': {'sub': [0], 'div': [1]}
        #     }
        # # data normalize
        # data_norm = config['data_norm']
        # t = data_norm['inp']
        # self.inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).to(self.device)
        # self.inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).to(self.device)
        # t = data_norm['gt']
        # self.gt_sub = torch.FloatTensor(t['sub']).view(1, 1, -1).to(self.device)
        # self.gt_div = torch.FloatTensor(t['div']).view(1, 1, -1).to(self.device)

    def forward(self, lr, coord=None, cell=None, scale=1, kernel=None, state='test'):
        # lr = (lr - self.inp_sub) / self.inp_div
        with torch.no_grad():
            feature = self.encoder(lr)  # fix
            # 💡 魔法分流：仅把第 0 层的切片 (单通道) 切出来，送给 SimSiam 提取全局退化特征！
            #feature = self.encoder(lr[:, 0:1, :, :])
            # 🌟 2.5D 加权平均退化提取魔法
            # 判断：如果输入是双通道，且坐标是 3D (包含 Z_rel)
            # if lr.shape[1] == 2 and coord.shape[-1] == 3:
            #     # coord 形状为 (B, Q, 3)，同一个 Batch 样本的 Z 坐标是一样的，取第 0 个点即可
            #     z_rel = coord[:, 0, 2]               # 形状: (B,)
                
            #     # 将 [-1, 1] 映射到 [0, 1] 的权重 alpha
            #     alpha = (z_rel + 1.0) / 2.0          # 形状: (B,)
                
            #     # 扩展维度以匹配图像 (B, 1, 1, 1)
            #     alpha = alpha.view(-1, 1, 1, 1)      
                
            #     # 剥离前后切片
            #     lr_0 = lr[:, 0:1, :, :]
            #     lr_1 = lr[:, 1:2, :, :]
                
            #     # 💡 按物理距离进行加权平均
            #     lr_for_style = (1.0 - alpha) * lr_0 + alpha * lr_1
                
            #     feature = self.encoder(lr_for_style)
                
            # else:
            #     # 兼容普通 2D 或单通道的回退机制
            #     feature = self.encoder(lr[:, 0:1, :, :])


        pred_rgb = self.SR(lr, coord, cell, feature)
        # pred_rgb = pred_rgb * self.gt_div + self.gt_sub
        # pred_rgb.clamp_(0, 1)

        return pred_rgb
