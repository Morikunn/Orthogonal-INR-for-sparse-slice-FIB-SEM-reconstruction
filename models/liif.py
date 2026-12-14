import torch
import torch.nn as nn
import torch.nn.functional as F

import models
from models import register
from utils import make_coord

import rff

class APT(nn.Module):
    def __init__(
            self, nin, nout, bias=True, act=nn.ReLU(True)):
        super(APT, self).__init__()

        self.mod = nn.Sequential(nn.Linear(nin, nout, bias=bias),
                                 nn.LeakyReLU(),
                                 nn.Linear(nout, nout, bias=bias),
                                 nn.Sigmoid())

    def forward(self, x):
        res = self.mod(x)
        return res

@register('liif')
class LIIF(nn.Module):

    def __init__(self, encoder_spec, imnet_spec=None,
                 local_ensemble=True, feat_unfold=True, cell_decode=True, degrade=True):
        super().__init__()
        self.local_ensemble = local_ensemble
        self.feat_unfold = feat_unfold
        self.cell_decode = cell_decode
        self.degrade = degrade

        self.encoder = models.make(encoder_spec)
        self.gaussian = rff.layers.GaussianEncoding(sigma=10.0, input_size=2, encoded_size=64)
        self.apt = APT(256, 64)

        if imnet_spec is not None:
            imnet_in_dim = self.encoder.out_dim
            if self.feat_unfold:
                imnet_in_dim *= 9
            imnet_in_dim += 64 * 2 # attach coord
            if self.cell_decode:
                imnet_in_dim += 2
            if self.degrade:
                imnet_in_dim += 64
            self.imnet = models.make(imnet_spec, args={'in_dim': imnet_in_dim})
        else:
            self.imnet = None

    def gen_feat(self, inp):
        self.feat = self.encoder(inp)
        return self.feat

    def query_rgb(self, coord, cell=None, degrade=None):
        feat = self.feat

        if self.imnet is None:
            ret = F.grid_sample(feat, coord.flip(-1).unsqueeze(1),
                mode='nearest', align_corners=False)[:, :, 0, :] \
                .permute(0, 2, 1)
            return ret

        if self.feat_unfold:
            feat = F.unfold(feat, 3, padding=1).view(
                feat.shape[0], feat.shape[1] * 9, feat.shape[2], feat.shape[3])

        if self.local_ensemble:
            vx_lst = [-1, 1]
            vy_lst = [-1, 1]
            eps_shift = 1e-6
        else:
            vx_lst, vy_lst, eps_shift = [0], [0], 0

        # field radius (global: [-1, 1])
        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2

        feat_coord = make_coord(feat.shape[-2:], flatten=False).cuda() \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(feat.shape[0], 2, *feat.shape[-2:])

        preds = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, 0] += vx * rx + eps_shift
                coord_[:, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                q_feat = F.grid_sample(
                    feat, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                q_coord = F.grid_sample(
                    feat_coord, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                rel_coord = coord - q_coord
                rel_coord[:, :, 0] *= feat.shape[-2]
                rel_coord[:, :, 1] *= feat.shape[-1]

                rel_coord = self.gaussian(rel_coord)
                # print(rel_coord.shape)

                inp = torch.cat([q_feat, rel_coord], dim=-1)

                if self.cell_decode:
                    rel_cell = cell.clone()
                    rel_cell[:, :, 0] *= feat.shape[-2]
                    rel_cell[:, :, 1] *= feat.shape[-1]
                    inp = torch.cat([inp, rel_cell], dim=-1)

                if self.degrade:
                    vector_degrade = self.apt(degrade)
                    vector_degrade = vector_degrade.unsqueeze(1).repeat(1, inp.shape[-2], 1)
                    inp = torch.cat([inp, vector_degrade], dim=-1)

                bs, q = coord.shape[:2]
                pred = self.imnet(inp.view(bs * q, -1)).view(bs, q, -1)
                preds.append(pred)

                area = torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1])
                areas.append(area + 1e-9)

        tot_area = torch.stack(areas).sum(dim=0)
        if self.local_ensemble:
            t = areas[0]; areas[0] = areas[3]; areas[3] = t
            t = areas[1]; areas[1] = areas[2]; areas[2] = t
        ret = 0
        for pred, area in zip(preds, areas):
            ret = ret + pred * (area / tot_area).unsqueeze(-1)
        return ret

    def forward(self, inp, coord, cell, degrade=None):
        self.gen_feat(inp)
        return self.query_rgb(coord, cell, degrade)

@register('liif_25d')
class LIIF25D(nn.Module):
    def __init__(self, encoder_spec, imnet_spec=None, local_ensemble=True, cell_decode=True, degrade=True):
        super().__init__()
        self.local_ensemble = local_ensemble
        self.cell_decode = cell_decode
        self.degrade = degrade

        import models
        # 1. 2D 特征提取器 (注意这里 RDN 的输入已经是双通道了)
        self.encoder = models.make(encoder_spec)
        
        # 2. 高频位置编码：注意 input_size=3，因为包含了 x, y, z_rel
        self.gaussian = rff.layers.GaussianEncoding(sigma=10.0, input_size=3, encoded_size=64)
        
        if self.degrade:
            self.apt = APT(256, 64)

        if imnet_spec is not None:
            imnet_in_dim = self.encoder.out_dim
            imnet_in_dim += 64 * 2 # Gaussian encoded rel_coord (3D)
            
            if self.cell_decode:
                imnet_in_dim += 3  # cell_x, cell_y, cell_z
                
            if self.degrade:
                imnet_in_dim += 64 
                
            self.imnet = models.make(imnet_spec, args={'in_dim': imnet_in_dim})
        else:
            self.imnet = None

    def gen_feat(self, inp):
        # 输入 inp: (B, 2, H, W) -> 输出 feat: (B, C, H, W)
        self.feat = self.encoder(inp)
        return self.feat

    def query_rgb(self, coord, cell=None, degrade=None):
        # 💉 捕获被注入的物理退化状态
        if degrade is None and hasattr(self, 'cur_degrade'):
            degrade = self.cur_degrade

        feat = self.feat 
        
        # 🌟 坐标分离：空间坐标用于查 2D 特征图，深度坐标送给 MLP
        coord_xy = coord[:, :, :2] # (B, Q, 2)
        coord_z = coord[:, :, 2:]  # (B, Q, 1)

        # 2D 局部聚合 (只在 X 和 Y 找 4 个邻居)
        if self.local_ensemble:
            vx_lst, vy_lst = [-1, 1], [-1, 1]
            eps_shift = 1e-6
        else:
            vx_lst, vy_lst, eps_shift = [0], [0], 0

        rx = 2 / feat.shape[-1] / 2
        ry = 2 / feat.shape[-2] / 2

        # 生成 2D 坐标系网格
        feat_coord_x = (torch.arange(feat.shape[-1], dtype=torch.float32, device=feat.device) + 0.5) / feat.shape[-1] * 2 - 1
        feat_coord_y = (torch.arange(feat.shape[-2], dtype=torch.float32, device=feat.device) + 0.5) / feat.shape[-2] * 2 - 1
        grid_y, grid_x = torch.meshgrid(feat_coord_y, feat_coord_x, indexing='ij')
        feat_coord = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(feat.shape[0], 2, feat.shape[-2], feat.shape[-1])

        preds = []
        areas = []
        
        for vx in vx_lst:
            for vy in vy_lst:
                # 1. 计算空间偏移
                coord_xy_ = coord_xy.clone()
                coord_xy_[:, :, 0] += vx * rx + eps_shift
                coord_xy_[:, :, 1] += vy * ry + eps_shift
                coord_xy_.clamp_(-1 + 1e-6, 1 - 1e-6)

                # 2. 从 2D Feature Map 中查询空间特征
                q_feat = F.grid_sample(
                    feat, coord_xy_.unsqueeze(2), mode='nearest', align_corners=False
                )[:, :, :, 0].permute(0, 2, 1)

                q_coord = F.grid_sample(
                    feat_coord, coord_xy_.unsqueeze(2), mode='nearest', align_corners=False
                )[:, :, :, 0].permute(0, 2, 1)

                # 3. 🌟 相对坐标融合：组合空间距离 (rel_x, rel_y) 与相对深度 (z_rel)
                rel_coord_xy = coord_xy - q_coord
                rel_coord_xy[:, :, 0] *= feat.shape[-1]
                rel_coord_xy[:, :, 1] *= feat.shape[-2]
                
                # 拼成 3D 相对坐标，送给 Gaussian Encoding
                rel_coord_3d = torch.cat([rel_coord_xy, coord_z], dim=-1)
                rel_coord_embed = self.gaussian(rel_coord_3d)

                inp = torch.cat([q_feat, rel_coord_embed], dim=-1)

                if self.cell_decode:
                    rel_cell = cell.clone()
                    rel_cell[:, :, 0] *= feat.shape[-1]
                    rel_cell[:, :, 1] *= feat.shape[-2]
                    # Z 轴 cell 本身在 wrapper 里算好了，直接拼进去
                    inp = torch.cat([inp, rel_cell], dim=-1)
                
                if self.degrade and degrade is not None:
                    vector_degrade = self.apt(degrade)
                    vector_degrade = vector_degrade.unsqueeze(1).expand(-1, inp.shape[-2], -1)
                    inp = torch.cat([inp, vector_degrade], dim=-1)

                # 4. 送入 Cascade MLP (输出仍为 B, Q, 2)
                bs, q = coord.shape[:2]
                pred = self.imnet(inp.view(bs * q, -1)).view(bs, q, -1)
                preds.append(pred)

                # 5. 聚合权重 (仅由 XY 平面的距离决定)
                area = torch.abs(rel_coord_xy[:, :, 0] * rel_coord_xy[:, :, 1])
                areas.append(area + 1e-9)

        if self.local_ensemble:
            tot_area = torch.stack(areas).sum(dim=0)
            t = areas[0]; areas[0] = areas[3]; areas[3] = t
            t = areas[1]; areas[1] = areas[2]; areas[2] = t
            
            ret = 0
            for pred, area in zip(preds, areas):
                ret = ret + pred * (area / tot_area).unsqueeze(-1)
        else:
            ret = preds[0]
            
        return ret

    def forward(self, inp, coord, cell, degrade=None):
        self.gen_feat(inp)
        return self.query_rgb(coord, cell, degrade)

@register('liif3d')
class LIIF3D(nn.Module):
    def __init__(self, encoder_spec, imnet_spec=None, local_ensemble=True, cell_decode=True, degrade=True):
        super().__init__()
        self.local_ensemble = local_ensemble
        self.cell_decode = cell_decode
        self.feat_unfold = False  # 3D 坚决不展开
        self.degrade = degrade    # 🌟 重新启用退化条件！

        import models
        self.encoder = models.make(encoder_spec)
        self.gaussian = rff.layers.GaussianEncoding(sigma=10.0, input_size=3, encoded_size=64)
        
        # 退化向量转换器 (将 256 维的 SimSiam 特征压到 64 维)
        if self.degrade:
            self.apt = APT(256, 64)

        if imnet_spec is not None:
            imnet_in_dim = self.encoder.out_dim
            imnet_in_dim += 64 * 2 
            
            if self.cell_decode:
                imnet_in_dim += 3 
                
            if self.degrade:
                imnet_in_dim += 64 # 🌟 将退化向量的维度留出来
                
            self.imnet = models.make(imnet_spec, args={'in_dim': imnet_in_dim})
        else:
            self.imnet = None

    def gen_feat(self, inp):
        self.feat = self.encoder(inp)
        return self.feat

    def query_rgb(self, coord, cell=None, degrade=None):
        # 🌟 核心修复：捕获被注入的物理退化状态
        if degrade is None and hasattr(self, 'cur_degrade'):
            degrade = self.cur_degrade

        feat = self.feat 
        rz = 2 / feat.shape[-3] / 2
        ry = 2 / feat.shape[-2] / 2
        rx = 2 / feat.shape[-1] / 2

        b, c, d, h, w = feat.shape
        vz = (torch.arange(d, dtype=torch.float, device=feat.device) + 0.5) / d * 2 - 1
        vy = (torch.arange(h, dtype=torch.float, device=feat.device) + 0.5) / h * 2 - 1
        vx = (torch.arange(w, dtype=torch.float, device=feat.device) + 0.5) / w * 2 - 1
        
        grid_z, grid_y, grid_x = torch.meshgrid(vz, vy, vx, indexing='ij')
        feat_coord = torch.stack([grid_x, grid_y, grid_z], dim=0).unsqueeze(0).expand(b, 3, d, h, w)

        if self.local_ensemble:
            vx_lst, vy_lst, vz_lst = [-1, 1], [-1, 1], [-1, 1]
            eps_shift = 1e-6
        else:
            vx_lst, vy_lst, vz_lst, eps_shift = [0], [0], [0], 0

        preds = []
        areas = []
        
        for vx in vx_lst:
            for vy in vy_lst:
                for vz in vz_lst:
                    coord_ = coord.clone()
                    coord_[:, :, 0] += vx * rx + eps_shift 
                    coord_[:, :, 1] += vy * ry + eps_shift 
                    coord_[:, :, 2] += vz * rz + eps_shift 
                    coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                    
                    q_feat = F.grid_sample(
                        feat, coord_.unsqueeze(1).unsqueeze(1),
                        mode='nearest', align_corners=False
                    )[:, :, 0, 0, :].permute(0, 2, 1)

                    q_coord = F.grid_sample(
                        feat_coord, coord_.unsqueeze(1).unsqueeze(1),
                        mode='nearest', align_corners=False
                    )[:, :, 0, 0, :].permute(0, 2, 1)

                    rel_coord = coord - q_coord
                    rel_coord[:, :, 0] *= feat.shape[-1]
                    rel_coord[:, :, 1] *= feat.shape[-2]
                    rel_coord[:, :, 2] *= feat.shape[-3]
                    
                    rel_coord_embed = self.gaussian(rel_coord)

                    inp = torch.cat([q_feat, rel_coord_embed], dim=-1)

                    if self.cell_decode:
                        rel_cell = cell.clone()
                        rel_cell[:, :, 0] *= feat.shape[-1]
                        rel_cell[:, :, 1] *= feat.shape[-2]
                        rel_cell[:, :, 2] *= feat.shape[-3]
                        inp = torch.cat([inp, rel_cell], dim=-1)
                    
                    # 🌟 核心修改：注入物理退化先验
                    if self.degrade and degrade is not None:
                        # degrade shape: (B, 256) -> (B, 64)
                        vector_degrade = self.apt(degrade)
                        # broadcast to match query points: (B, Q, 64)
                        vector_degrade = vector_degrade.unsqueeze(1).repeat(1, inp.shape[-2], 1)
                        inp = torch.cat([inp, vector_degrade], dim=-1)
                        
                    bs, q = coord.shape[:2]
                    pred = self.imnet(inp.view(bs * q, -1)).view(bs, q, -1)
                    preds.append(pred)

                    area = torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1] * rel_coord[:, :, 2])
                    areas.append(area + 1e-9)

        tot_area = torch.stack(areas).sum(dim=0)
        
        if self.local_ensemble:
            t = areas[0]; areas[0] = areas[7]; areas[7] = t
            t = areas[1]; areas[1] = areas[6]; areas[6] = t
            t = areas[2]; areas[2] = areas[5]; areas[5] = t
            t = areas[3]; areas[3] = areas[4]; areas[4] = t

        ret = 0
        for pred, area in zip(preds, areas):
            ret = ret + pred * (area / tot_area).unsqueeze(-1)
        return ret

    def forward(self, inp, coord, cell, degrade=None):
        self.gen_feat(inp)
        return self.query_rgb(coord, cell, degrade)