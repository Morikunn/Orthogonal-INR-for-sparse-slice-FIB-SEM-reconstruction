import torch.nn as nn
import torch
from models import register

@register('mlp')
class MLP(nn.Module):

    def __init__(self, in_dim, out_dim, hidden_list):
        super().__init__()
        layers = []
        lastv = in_dim
        for hidden in hidden_list:
            layers.append(nn.Linear(lastv, hidden))
            layers.append(nn.ReLU())
            lastv = hidden
        layers.append(nn.Linear(lastv, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        shape = x.shape[:-1]
        x = self.layers(x.view(-1, x.shape[-1]))
        return x.view(*shape, -1)


@register('mlp_y_branch') # 在 yaml 中你可以将 imnet: mlp 改为 imnet: mlp_y_branch
class MLP_YBranch(nn.Module):
    def __init__(self, in_dim, out_dim=2, hidden_list=[256, 256, 256, 256]):
        super().__init__()
        
        # 1. 共享骨干 (Shared Layers): 负责提炼基础的隐式空间特征
        # 假设 hidden_list 是 4 层，我们用前 2 层作为共享层
        shared_layers = []
        last_dim = in_dim
        for hidden_dim in hidden_list[:2]:
            shared_layers.append(nn.Linear(last_dim, hidden_dim))
            shared_layers.append(nn.ReLU())
            last_dim = hidden_dim
        self.shared_net = nn.Sequential(*shared_layers)
        
        # 2. 深度专属头 (Depth Head): 专注于几何拓扑与锐利边缘
        depth_layers = []
        depth_dim = last_dim
        for hidden_dim in hidden_list[2:]:
            depth_layers.append(nn.Linear(depth_dim, hidden_dim))
            depth_layers.append(nn.ReLU())
            depth_dim = hidden_dim
        depth_layers.append(nn.Linear(depth_dim, 1)) # 通道 1: Depth
        self.depth_head = nn.Sequential(*depth_layers)
        
        # 3. 灰度专属头 (Grayscale Head): 专注于光影渐变与材质
        gray_layers = []
        gray_dim = last_dim
        for hidden_dim in hidden_list[2:]:
            gray_layers.append(nn.Linear(gray_dim, hidden_dim))
            gray_layers.append(nn.ReLU())
            gray_dim = hidden_dim
        gray_layers.append(nn.Linear(gray_dim, 1)) # 通道 0: Grayscale
        self.gray_head = nn.Sequential(*gray_layers)
    
    def forward(self, x):
        # 1. 骨干网络提取特征 (现在它完全是一个 Depth Backbone 了)
        shared_feat = self.shared_net(x)
        
        # 2. 深度分支正常计算，梯度会畅通无阻地流回 shared_net
        pred_depth = self.depth_head(shared_feat)
        
        # 3. 🚨 核心阻断：给特征套上防弹衣！🚨
        # .detach() 会创建一个共享数据但不需要计算梯度的张量
        # 灰度分支依然能看到几何特征，但它的 Loss 反向传播到这里时会瞬间停止！
        gray_input = shared_feat.detach() 
        
        pred_gray = self.gray_head(gray_input)
        
        return torch.cat([pred_gray, pred_depth], dim=-1)

    # def forward(self, x):
    #     # x shape: [Batch, N, in_dim]
    #     shared_feat = self.shared_net(x)
        
    #     pred_gray = self.gray_head(shared_feat)
    #     pred_depth = self.depth_head(shared_feat)
        
    #     # 拼接回 [Batch, N, 2] 以兼容 liif.py 和 train_INR.py
    #     return torch.cat([pred_gray, pred_depth], dim=-1)


@register('mlp_cascade') # 在 yaml 中你可以将 imnet: mlp 改为 imnet: mlp_cascade
class MLP_Cascade(nn.Module):
    def __init__(self, in_dim, out_dim=2, hidden_list=[256, 256, 256, 256]):
        super().__init__()
        
        # 1. 深度级联主干 (Depth Network)
        # 它贯穿整个网络的前半部分，提取极其深度的几何特征
        depth_layers = []
        last_dim = in_dim
        for hidden_dim in hidden_list[:-1]: # 保留最后一层作为特征给灰度头用
            depth_layers.append(nn.Linear(last_dim, hidden_dim))
            depth_layers.append(nn.ReLU())
            last_dim = hidden_dim
        self.depth_net = nn.Sequential(*depth_layers)
        
        # 深度的最终输出层
        self.depth_out = nn.Linear(last_dim, 1)
        
        # 2. 灰度条件分支 (Grayscale Conditional Branch)
        # 将原始输入 x 与 深度提取出的深层特征 (last_dim) 拼接
        # 强迫灰度预测建立在已知几何特征的基础之上
        gray_in_dim = in_dim + last_dim 
        self.gray_net = nn.Sequential(
            nn.Linear(gray_in_dim, hidden_list[-1]),
            nn.ReLU(),
            nn.Linear(hidden_list[-1], 1)
        )
    
    def forward(self, x):
        # 1. 深度主干提取几何特征
        depth_feat = self.depth_net(x)
        # 吐出预测的 Depth，梯度正常回传
        pred_depth = self.depth_out(depth_feat)
        
        # 2. 🚨 核心阻断：将原始坐标/图像特征 与 "截断梯度的" 几何特征 拼接！🚨
        # 灰度网络必须看着地形来画画，但绝对不允许它的画笔弄坏地形
        gray_input = torch.cat([x, depth_feat.detach()], dim=-1)
        
        # 吐出预测的 Grayscale，它的梯度只能更新 self.gray_net 的权重
        pred_gray = self.gray_net(gray_input) 
        
        return torch.cat([pred_gray, pred_depth], dim=-1)

    # def forward(self, x):
    #     # x shape: [Batch, N, in_dim]
        
    #     # 提取几何特征
    #     depth_feat = self.depth_net(x)
    #     # 吐出预测的 Depth
    #     pred_depth = self.depth_out(depth_feat)
        
    #     # 核心：将原始坐标/图像特征 与 几何特征 拼接！
    #     gray_input = torch.cat([x, depth_feat], dim=-1)
    #     # 吐出预测的 Grayscale
    #     pred_gray = self.gray_net(gray_input)
        
    #     # 拼接回 [Batch, N, 2] 
    #     return torch.cat([pred_gray, pred_depth], dim=-1)




@register('mlp_cascade_v2') # 在 yaml 中你可以将 imnet: mlp_cascade 改为 mlp_cascade_v2
class MLP_CascadeV2(nn.Module):
    def __init__(self, in_dim, out_dim=2, hidden_list=[256, 256, 256, 256, 256, 256]):
        super().__init__()
        
        # 为了保证 yaml 参数的兼容性，我们默认取 hidden_list 的维度作为宽度
        hidden_dim = hidden_list[0] if len(hidden_list) > 0 else 256
        
        # 1. 浅层共享主干 (Shared Trunk)
        # 负责初步的空间特征映射，层数较短，仅受 SDF (Depth) 梯度驱动
        self.shared_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 2. SDF / Depth 深度长支线 (Geometry Branch)
        # 负责刻画复杂的表面距离场
        sdf_layers = []
        for _ in range(4): # 独立加深 4 层
            sdf_layers.append(nn.Linear(hidden_dim, hidden_dim))
            sdf_layers.append(nn.ReLU())
        self.sdf_net = nn.Sequential(*sdf_layers)
        self.sdf_out = nn.Linear(hidden_dim, 1) # 最终输出 Depth/SDF
        
        # 3. Grayscale 灰度长支线 (Texture Branch)
        # 接收: 原始坐标 x (in_dim) + 共享的底层几何特征 (hidden_dim)
        gray_layers = []
        gray_in_dim = in_dim + hidden_dim 
        
        gray_layers.append(nn.Linear(gray_in_dim, hidden_dim))
        gray_layers.append(nn.ReLU())
        for _ in range(3): # 独立加深，保持与几何支线相当的参数量
            gray_layers.append(nn.Linear(hidden_dim, hidden_dim))
            gray_layers.append(nn.ReLU())
        self.gray_net = nn.Sequential(*gray_layers)
        self.gray_out = nn.Linear(hidden_dim, 1) # 最终输出灰度
        
    def forward(self, x):
        # 1. 浅层主干提取底层公共特征 (形貌雏形)
        shared_feat = self.shared_net(x)
        
        # 2. SDF支线独立推断，梯度正常穿透回传到 shared_net
        sdf_feat = self.sdf_net(shared_feat)
        #sdf_feat = self.sdf_net(shared_feat.detach())
        pred_depth = self.sdf_out(sdf_feat)
        
        # 3. 🚨 灰度支线推断 (核心继承了你的巧妙设计) 🚨
        # 拼接原始输入 x，并截断 shared_feat 的梯度
        # 灰度网络拥有了绝对坐标和几何参考，但无法破坏底层 SDF
        gray_input = torch.cat([x, shared_feat.detach()], dim=-1)
        #gray_input = torch.cat([x, shared_feat], dim=-1)
        gray_feat = self.gray_net(gray_input)
        pred_gray = self.gray_out(gray_feat)
        
        # 4. 🚨 严格保持与原版相同的输出格式 🚨
        # [..., 0] = Grayscale, [..., 1] = Depth/SDF
        return torch.cat([pred_gray, pred_depth], dim=-1)

import torch.nn.functional as F
@register('mlp_nerf_style')
class MLP_NeRF_Style(nn.Module):
    """
    融合 NeRF 与 DeepSDF 思想的进阶版 MLP。
    支持在中间层注入原始输入 (Skip Connection)，缓解坐标遗忘。
    """
    def __init__(self, in_dim, out_dim=1, hidden_list=[256, 256, 256, 256, 256, 256, 256, 256], 
                 skip_layer=4, activation='relu'):
        super().__init__()
        
        self.skip_layer = skip_layer
        self.layers = nn.ModuleList()
        self.activation_type = activation.lower()
        
        lastv = in_dim
        for i, hidden in enumerate(hidden_list):
            # 🚨 核心：在 skip_layer 处，将原始的 in_dim (含特征与坐标) 重新拼接进来
            if i == self.skip_layer:
                lastv = lastv + in_dim
                
            self.layers.append(nn.Linear(lastv, hidden))
            lastv = hidden
            
        self.out_layer = nn.Linear(lastv, out_dim)

    def activation(self, x):
        if self.activation_type == 'softplus':
            return F.softplus(x, beta=100) # SDF 支线用，保证一阶导数连续
        else:
            return F.relu(x)               # SEM 支线用，保持锐利

    def forward(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            # 🚨 核心：中间层信息回注 (Injection)
            if i == self.skip_layer:
                h = torch.cat([h, x], dim=-1)
                
            h = self.activation(layer(h))
            
        return self.out_layer(h)