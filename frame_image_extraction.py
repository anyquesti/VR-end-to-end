import cv2
import os
from pathlib import Path


def extract_frames_from_videos(input_dir, output_dir, sample_rate=1, video_exts=('.mp4', '.avi', '.mov')):
    """
    遍历文件夹中的所有视频，按帧号组织输出（每帧一个文件夹，包含所有相机的图）

    Args:
        input_dir: 输入文件夹路径（包含多个视频，如 cam00.mp4, cam01.mp4）
        output_dir: 输出文件夹根目录
        sample_rate: 每N帧提取1帧（默认1，即全部提取；30表示每秒抽1帧）
        video_exts: 视频文件扩展名元组
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 获取当前文件夹（不包括子文件夹）中的所有视频文件
    video_files = []
    for ext in video_exts:
        video_files.extend(input_path.glob(f'*{ext}'))

    # 按文件名排序，确保 cam00, cam01, cam02... 顺序正确
    video_files = sorted(video_files)

    if not video_files:
        print(f"未在 {input_dir} 中找到视频文件")
        return

    print(f"找到 {len(video_files)} 个视频文件：")
    for v in video_files:
        print(f"  - {v.name}")

    # 打开所有视频，获取信息
    caps = {}
    video_names = []
    min_frames = float('inf')

    for video_file in video_files:
        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            print(f"警告：无法打开视频 {video_file.name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_name = video_file.stem  # 文件名不带扩展名，如 cam00

        caps[video_name] = cap
        video_names.append(video_name)
        min_frames = min(min_frames, total_frames)
        print(f"{video_name}: 共 {total_frames} 帧")

    if not caps:
        print("没有可用的视频文件")
        return

    print(f"\n对齐帧数：{min_frames}（取最短视频，确保帧对齐）")

    # 开始逐帧处理
    original_frame_idx = 0  # 原始帧索引
    saved_frame_idx = 0  # 保存的帧索引（考虑sample_rate）

    while original_frame_idx < min_frames:
        # 检查是否需要保存这一帧
        should_save = (original_frame_idx % sample_rate == 0)

        if should_save:
            # 创建这一帧的文件夹：output/frame_0000/
            frame_dir = output_path / f"frame_{saved_frame_idx:04d}"
            frame_dir.mkdir(parents=True, exist_ok=True)

            # 从每个视频中读取这一帧并保存
            for video_name, cap in caps.items():
                ret, frame = cap.read()
                if ret:
                    # 保存为：output/frame_0000/cam00.jpg
                    output_file = frame_dir / f"{video_name}.jpg"
                    cv2.imwrite(str(output_file), frame)

            if saved_frame_idx % 10 == 0:
                print(f"已保存第 {saved_frame_idx} 帧（原始第 {original_frame_idx} 帧）到 {frame_dir}")

            saved_frame_idx += 1
        else:
            # 不保存，但要把视频指针往前推（grab比read快，不解码图像）
            for cap in caps.values():
                cap.grab()

        original_frame_idx += 1

    # 释放所有视频
    for cap in caps.values():
        cap.release()

    print(f"\n完成！共处理 {original_frame_idx} 帧，保存 {saved_frame_idx} 帧")
    print(f"输出路径：{output_dir}")
    print(f"文件夹结构示例：{output_dir}/frame_0000/cam00.jpg, cam01.jpg...")


# 使用示例
if __name__ == "__main__":
    input_dir = r"input"
    output_dir = r"output"

    extract_frames_from_videos(
        input_dir=input_dir,
        output_dir=output_dir,
        sample_rate=1  # 1=提取所有帧；30=每秒抽1帧（适合测试）
    )
