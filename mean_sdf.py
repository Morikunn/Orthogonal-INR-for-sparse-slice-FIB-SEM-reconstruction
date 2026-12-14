import argparse
import numpy as np
import tifffile  # 强烈推荐用 tifffile 处理 3D 浮点体积

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--yz', help='path to yz reconstructed SDF volume (float32 .tif)', required=True)
    parser.add_argument('--xz', help='path to xz reconstructed SDF volume (float32 .tif)', required=True)
    parser.add_argument('--save_sdf', help='path to save the fused Float32 SDF volume', required=True)
    parser.add_argument('--save_mask', help='path to save the final binarized mask from fused SDF', default='')
    args = parser.parse_args()

    print(f"📥 正在读取 YZ 物理距离场: {args.yz}")
    yz = tifffile.imread(args.yz).astype(np.float32)
    
    print(f"📥 正在读取 XZ 物理距离场: {args.xz}")
    xz = tifffile.imread(args.xz).astype(np.float32)

    # 尺寸防呆校验（防止读取错不同的样本）
    if yz.shape != xz.shape:
        raise ValueError(f"🚨 致命错误！\nYZ 体积尺寸 {yz.shape} 与 XZ 体积尺寸 {xz.shape} 不匹配！\n请检查是否传入了同一个样本的推理结果。")

    print("🧬 正在执行 3D SDF 场平滑均值融合...")
    # --- ✨ 核心魔法：连续场的几何求均值 ✨ ---
    # 这不是像素模糊，这是两个 3D 距离场的拓扑中和！
    mean_sdf = (yz + xz) / 2.0
    
    # 🚨 绝对不能转为 uint8！必须保持 32位 浮点数，保留负数和物理极值！
    mean_sdf = mean_sdf.astype(np.float32)

    print(f"💾 正在保存融合后的 3D SDF 场: {args.save_sdf}")
    # 保存高精度 SDF 浮点场
    tifffile.imwrite(args.save_sdf, mean_sdf)

    # --- 💡 附赠功能：基于融合后最完美的 SDF 场，切出最终的 Mask ---
    if args.save_mask:
        print("✂️ 正在依据 SDF > 0 的第一性原理提取最终的高精度二值 Mask...")
        
        # 没有任何阈值纠结，严格大于 0 就是孔隙！
        # 乘 255 是为了兼容常见的图像软件查看
        final_mask = ((mean_sdf > 0).astype(np.uint8) * 255)
        
        print(f"💾 正在保存最终高保真 Mask: {args.save_mask}")
        tifffile.imwrite(args.save_mask, final_mask)
        
    print("✅ SDF 融合与物理边界提取大功告成！")