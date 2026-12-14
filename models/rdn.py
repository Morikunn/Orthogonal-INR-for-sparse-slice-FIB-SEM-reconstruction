# Residual Dense Network for Image Super-Resolution
# https://arxiv.org/abs/1802.08797
# modified from: https://github.com/thstkdgus35/EDSR-PyTorch

from argparse import Namespace

import torch
import torch.nn as nn

from models import register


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


class RDB_Conv(nn.Module):
    def __init__(self, inChannels, growRate, kSize=3):
        super(RDB_Conv, self).__init__()
        Cin = inChannels
        G = growRate
        self.conv = nn.Sequential(*[
            nn.Conv2d(Cin, G, kSize, padding=(kSize - 1) // 2, stride=1),
            nn.ReLU()
        ])

    def forward(self, x):
        out = self.conv(x)
        return torch.cat((x, out), 1)


class RDB(nn.Module):
    def __init__(self, growRate0, growRate, nConvLayers, kSize=3):
        super(RDB, self).__init__()
        G0 = growRate0
        G = growRate
        C = nConvLayers

        convs = []
        for c in range(C):
            convs.append(RDB_Conv(G0 + c * G, G))
        self.convs = nn.Sequential(*convs)
        self.apt = APT(nin=256, nout=64)

        self.attention = False

        # Local Feature Fusion
        self.LFF = nn.Conv2d(G0 + C * G, G0, 1, padding=0, stride=1)

    def forward(self, x):
        return self.LFF(self.convs(x)) + x


class RDN(nn.Module):
    def __init__(self, args):
        super(RDN, self).__init__()
        self.args = args
        r = args.scale[0]
        G0 = args.G0
        kSize = args.RDNkSize

        # number of RDB blocks, conv layers, out channels
        self.D, C, G = {
            'A': (20, 6, 32),
            'B': (16, 8, 64),
        }[args.RDNconfig]

        # Shallow feature extraction net
        self.SFENet1 = nn.Conv2d(args.n_colors, G0, kSize, padding=(kSize - 1) // 2, stride=1)
        self.SFENet2 = nn.Conv2d(G0, G0, kSize, padding=(kSize - 1) // 2, stride=1)

        # Redidual dense blocks and dense feature fusion
        self.RDBs = nn.ModuleList()
        for i in range(self.D):
            self.RDBs.append(
                RDB(growRate0=G0, growRate=G, nConvLayers=C)
            )

        # Global Feature Fusion
        self.GFF = nn.Sequential(*[
            nn.Conv2d(self.D * G0, G0, 1, padding=0, stride=1),
            nn.Conv2d(G0, G0, kSize, padding=(kSize - 1) // 2, stride=1)
        ])

        self.apt = APT(nin=256, nout=64)


        if args.no_upsampling:
            self.out_dim = G0
        else:
            self.out_dim = args.n_colors
            # Up-sampling net
            if r == 2 or r == 3:
                self.UPNet = nn.Sequential(*[
                    nn.Conv2d(G0, G * r * r, kSize, padding=(kSize - 1) // 2, stride=1),
                    nn.PixelShuffle(r),
                    nn.Conv2d(G, args.n_colors, kSize, padding=(kSize - 1) // 2, stride=1)
                ])
            elif r == 4:
                self.UPNet = nn.Sequential(*[
                    nn.Conv2d(G0, G * 4, kSize, padding=(kSize - 1) // 2, stride=1),
                    nn.PixelShuffle(2),
                    nn.Conv2d(G, G * 4, kSize, padding=(kSize - 1) // 2, stride=1),
                    nn.PixelShuffle(2),
                    nn.Conv2d(G, args.n_colors, kSize, padding=(kSize - 1) // 2, stride=1)
                ])
            else:
                raise ValueError("scale must be 2 or 3 or 4.")

    def forward(self, x):
        f__1 = self.SFENet1(x)
        x = self.SFENet2(f__1)

        RDBs_out = []
        for i in range(self.D):
            x = self.RDBs[i](x)
            RDBs_out.append(x)

        x = self.GFF(torch.cat(RDBs_out, 1))
        x += f__1

        if self.args.no_upsampling:
            return x
        else:
            return self.UPNet(x)


# @register('rdn')
# def make_rdn(G0=64, RDNkSize=3, RDNconfig='B',
#              scale=2, no_upsampling=False):
#     args = Namespace()
#     args.G0 = G0
#     args.RDNkSize = RDNkSize
#     args.RDNconfig = RDNconfig

#     args.scale = [scale]
#     args.no_upsampling = no_upsampling

#     args.n_colors = 1
#     return RDN(args)

@register('rdn')
def make_rdn(G0=64, RDNkSize=3, RDNconfig='B',
             scale=2, no_upsampling=False, n_colors=1): # ✨ 这里新增了 n_colors=1 作为可选参数
    args = Namespace()
    args.G0 = G0
    args.RDNkSize = RDNkSize
    args.RDNconfig = RDNconfig

    args.scale = [scale]
    args.no_upsampling = no_upsampling

    # ✨ 核心修改：不再写死，而是使用传入的参数
    args.n_colors = n_colors 
    return RDN(args)


# 基础的 3D 残差密集卷积块
class RDB_Conv3D(nn.Module):
    def __init__(self, inChannels, growRate, kSize=3):
        super(RDB_Conv3D, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(inChannels, growRate, kSize, padding=(kSize - 1) // 2, stride=1),
            nn.ReLU()
        )

    def forward(self, x):
        out = self.conv(x)
        return torch.cat((x, out), 1)

# 3D 残差密集块 (RDB)
class RDB3D(nn.Module):
    def __init__(self, growRate0, growRate, nConvLayers, kSize=3):
        super(RDB3D, self).__init__()
        convs = []
        for c in range(nConvLayers):
            convs.append(RDB_Conv3D(growRate0 + c * growRate, growRate, kSize))
        self.convs = nn.Sequential(*convs)
        
        # 局部特征融合 (Local Feature Fusion) 降维
        self.LFF = nn.Conv3d(growRate0 + nConvLayers * growRate, growRate0, 1, padding=0, stride=1)

    def forward(self, x):
        return self.LFF(self.convs(x)) + x

# 主体 3D 提取网络
class RDN3D(nn.Module):
    def __init__(self, args):
        super(RDN3D, self).__init__()
        self.args = args
        G0 = args.G0
        kSize = args.RDNkSize

        # 控制网络深度 (为了防止 3D 爆显存，建议在 YAML 中使用较小的配置，如 'B' 甚至更小)
        self.D, C, G = {
            'A': (20, 6, 32),
            'B': (16, 8, 64),
            'C': (8, 4, 32), # 🌟 新增轻量化选项，防止 OOM
        }[args.RDNconfig]

        # 浅层特征提取
        self.SFENet1 = nn.Conv3d(args.n_colors, G0, kSize, padding=(kSize - 1) // 2, stride=1)
        self.SFENet2 = nn.Conv3d(G0, G0, kSize, padding=(kSize - 1) // 2, stride=1)

        # 3D 残差密集块级联
        self.RDBs = nn.ModuleList([RDB3D(G0, G, C, kSize) for _ in range(self.D)])

        # 全局特征融合
        self.GFF = nn.Sequential(
            nn.Conv3d(self.D * G0, G0, 1, padding=0, stride=1),
            nn.Conv3d(G0, G0, kSize, padding=(kSize - 1) // 2, stride=1)
        )
        
        # 强制不使用反卷积上采样，直接输出 Feature Grid
        self.out_dim = G0 

    def forward(self, x):
        f__1 = self.SFENet1(x)
        x = self.SFENet2(f__1)

        RDBs_out = []
        for i in range(self.D):
            x = self.RDBs[i](x)
            RDBs_out.append(x)

        x = self.GFF(torch.cat(RDBs_out, 1))
        x += f__1

        return x

@register('rdn3d')
def make_rdn3d(G0=64, RDNkSize=3, RDNconfig='B', scale=2, no_upsampling=True, n_colors=1):
    args = Namespace()
    args.G0 = G0
    args.RDNkSize = RDNkSize
    args.RDNconfig = RDNconfig
    args.scale = [scale]
    
    # 在 3D 模式下，强制锁定不使用 PixelShuffle
    args.no_upsampling = True 
    args.n_colors = n_colors 
    return RDN3D(args)