#!/usr/bin/env python3
"""
优化现有的大GIF文件，减小文件大小
"""

import os
import sys
import glob
from PIL import Image
import numpy as np

def optimize_gif(input_path, output_path=None, max_frames=500, resize=(320, 320)):
    """
    优化GIF文件
    
    Args:
        input_path: 输入GIF路径
        output_path: 输出路径，None表示覆盖原文件
        max_frames: 最大帧数
        resize: 目标尺寸 (width, height)
    """
    if output_path is None:
        output_path = input_path.replace('.gif', '_optimized.gif')
    
    print(f"处理: {input_path}")
    
    # 读取GIF
    try:
        img = Image.open(input_path)
    except Exception as e:
        print(f"❌ 无法打开文件: {e}")
        return False
    
    # 提取所有帧
    frames = []
    try:
        while True:
            frame = img.copy()
            # 转换为RGB
            if frame.mode != 'RGB':
                frame = frame.convert('RGB')
            frames.append(frame)
            img.seek(img.tell() + 1)
    except EOFError:
        pass
    
    original_frames = len(frames)
    original_size = os.path.getsize(input_path) / (1024 * 1024)  # MB
    
    print(f"  原始: {original_frames} 帧, {img.size[0]}x{img.size[1]}, {original_size:.1f} MB")
    
    # 采样帧
    if len(frames) > max_frames:
        step = len(frames) // max_frames
        frames = frames[::step]
        print(f"  采样: {original_frames} → {len(frames)} 帧")
    
    # 缩放
    if resize is not None:
        resized_frames = []
        for frame in frames:
            frame = frame.resize(resize, Image.LANCZOS)
            resized_frames.append(frame)
        frames = resized_frames
        print(f"  缩放: {img.size[0]}x{img.size[1]} → {resize[0]}x{resize[1]}")
    
    # 保存优化后的GIF
    try:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=33,  # 约30 fps
            loop=0,
            optimize=True
        )
        
        new_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        reduction = (1 - new_size / original_size) * 100
        
        print(f"✓ 已保存: {output_path}")
        print(f"  新文件: {len(frames)} 帧, {resize[0]}x{resize[1]}, {new_size:.1f} MB")
        print(f"  压缩率: {reduction:.1f}% (减小了 {original_size - new_size:.1f} MB)")
        return True
        
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        return False

def main():
    """批量优化GIF文件"""
    
    video_dir = "Proj/results/videos"
    
    if not os.path.exists(video_dir):
        print(f"❌ 目录不存在: {video_dir}")
        return
    
    # 查找所有GIF文件
    gif_files = glob.glob(os.path.join(video_dir, "*.gif"))
    
    # 排除已优化的文件
    gif_files = [f for f in gif_files if '_optimized' not in f]
    
    if not gif_files:
        print(f"未找到需要优化的GIF文件")
        return
    
    print(f"找到 {len(gif_files)} 个GIF文件")
    print("="*60)
    
    success_count = 0
    total_saved = 0
    
    for gif_file in gif_files:
        original_size = os.path.getsize(gif_file) / (1024 * 1024)
        
        if optimize_gif(gif_file, max_frames=500, resize=(320, 320)):
            output_file = gif_file.replace('.gif', '_optimized.gif')
            new_size = os.path.getsize(output_file) / (1024 * 1024)
            total_saved += (original_size - new_size)
            success_count += 1
        
        print("-"*60)
    
    print(f"\n✅ 优化完成!")
    print(f"   成功: {success_count}/{len(gif_files)}")
    print(f"   总共节省: {total_saved:.1f} MB")
    print(f"\n📁 优化后的文件在同一目录，文件名带 '_optimized' 后缀")
    print(f"   如果确认优化文件可以打开，可以删除原始大文件")

if __name__ == '__main__':
    main()


