import open3d as o3d
import numpy as np
import json
import os
import glob

def remove_outliers(pcd, nb_neighbors=20, std_ratio=2.0):
    """统计离群点去除"""
    cl, ind = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )
    return pcd.select_by_index(ind)

def voxel_downsample(pcd, voxel_size=0.01):
    """体素降采样"""
    return pcd.voxel_down_sample(voxel_size=voxel_size)

def align_by_bbox_center(static_pcd, dynamic_pcd):
    """基于包围盒中心对齐"""
    static_bbox = static_pcd.get_axis_aligned_bounding_box()
    dynamic_bbox = dynamic_pcd.get_axis_aligned_bounding_box()
    center_s = static_bbox.get_center()
    center_d = dynamic_bbox.get_center()
    offset = center_s - center_d
    dynamic_pcd.translate(offset)
    return dynamic_pcd, offset

def icp_sequence_registration(dynamic_frames, base_idx=0, threshold=0.02):
    """ICP时序配准"""
    registered = [dynamic_frames[base_idx]]
    current = dynamic_frames[base_idx]
    for i in range(base_idx + 1, len(dynamic_frames)):
        target = dynamic_frames[i]
        reg_p2p = o3d.pipelines.registration.registration_icp(
            target, current, threshold, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane()
        )
        target.transform(reg_p2p.transformation)
        registered.append(target)
        current = target
    return registered

def save_metadata(dynamic_frames, output_dir, fps=30):
    """生成metadata.json"""
    sequence_info = {
        "total_frames": len(dynamic_frames),
        "fps": fps,
        "frames": []
    }
    for idx, pcd in enumerate(dynamic_frames):
        bbox = pcd.get_axis_aligned_bounding_box()
        frame_meta = {
            "frame_idx": idx,
            "timestamp": idx / fps,
            "bbox_center": bbox.get_center().tolist(),
            "bbox_extent": bbox.get_extent().tolist()
        }
        sequence_info["frames"].append(frame_meta)
    with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
        json.dump(sequence_info, f, indent=2)

def main():
    home_dir = os.path.dirname(os.path.abspath(__file__))
    static_path = os.path.join(home_dir, "output", "static_model", "point_cloud.ply")
    dynamic_dir = os.path.join(home_dir, "output", "dynamic_model")
    output_dir = os.path.join(home_dir, "output", "fused")
    os.makedirs(output_dir, exist_ok=True)

    # 1. 读取并处理静态点云
    static_pcd = o3d.io.read_point_cloud(static_path)
    static_pcd = remove_outliers(static_pcd, nb_neighbors=20, std_ratio=2.0)
    static_pcd = voxel_downsample(static_pcd, voxel_size=0.01)
    o3d.io.write_point_cloud(
        os.path.join(output_dir, "point_cloud.ply"),
        static_pcd,
        write_ascii=False
    )

    # 2. 读取动态序列
    batch_dirs = sorted(glob.glob(os.path.join(dynamic_dir, "batch_*")))
    dynamic_frames = []
    for batch_dir in batch_dirs:
        ply_files = sorted(glob.glob(os.path.join(batch_dir, "*.ply")))
        for f in ply_files:
            pcd = o3d.io.read_point_cloud(f)
            if len(pcd.points) > 0:
                dynamic_frames.append(pcd)

    # 3. 动态帧去噪
    dynamic_frames = [remove_outliers(pcd, nb_neighbors=20, std_ratio=2.0) for pcd in dynamic_frames]

    # 4. 包围盒中心对齐
    if len(dynamic_frames) > 0:
        dynamic_frames[0], offset = align_by_bbox_center(static_pcd, dynamic_frames[0])
        for i in range(1, len(dynamic_frames)):
            dynamic_frames[i].translate(offset)

    # 5. ICP时序配准
    dynamic_frames = icp_sequence_registration(dynamic_frames, base_idx=0, threshold=0.02)

    # 6. 保存动态序列与元数据
    for idx, pcd in enumerate(dynamic_frames):
        frame_name = f"Frame_{idx:04d}.ply"
        o3d.io.write_point_cloud(
            os.path.join(output_dir, frame_name),
            pcd,
            write_ascii=False
        )
    save_metadata(dynamic_frames, output_dir, fps=30)
    print("后处理与坐标对齐完成，输出至:", output_dir)

if __name__ == "__main__":
    main()
