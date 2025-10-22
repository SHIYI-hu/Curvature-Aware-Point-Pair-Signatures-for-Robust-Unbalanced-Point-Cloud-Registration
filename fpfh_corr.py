import os
import numpy as np
import open3d as o3d

# Read point cloud file (including all coordinate lines)
def read_txt_point_cloud(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()  # Read all lines without skipping any
    points = np.array([list(map(float, line.split())) for line in lines])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd

# Compute FPFH features (using raw point cloud without downsampling)
def compute_fpfh(pcd, radius_normal_factor=2.0, radius_feature_factor=5.0):
    # Estimate normals
    radius_normal = radius_normal_factor
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    # Compute FPFH features
    radius_feature = radius_feature_factor
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return fpfh

# Match features and generate point pairs, returning top_k matches for each source point
def find_correspondences(source_fpfh, target_fpfh, top_k=N, max_correspondences=100000):
    source_features = source_fpfh.data.T
    target_data = target_fpfh.data.T
    correspondences = []
    
    # Use Open3D’s KDTreeFlann to find nearest neighbors
    target_tree = o3d.geometry.KDTreeFlann(target_fpfh)
    for i, feat in enumerate(source_features):
        [k, idx, _] = target_tree.search_knn_vector_xd(feat, top_k)
        for j in idx:
            correspondences.append((i, j))
    
    return sorted(correspondences[:max_correspondences], key=lambda x: x[0])

# Save point pairs to file
def write_point_pairs(source_pcd, target_pcd, correspondences, output_file):
    src_pts = np.asarray(source_pcd.points)
    tgt_pts = np.asarray(target_pcd.points)
    with open(output_file, 'w') as f:
        for i, j in correspondences:
            f.write(f"{src_pts[i][0]} {src_pts[i][1]} {src_pts[i][2]} "
                    f"{tgt_pts[j][0]} {tgt_pts[j][1]} {tgt_pts[j][2]}\n")

# Traverse and process KITTI folders
def process_kitti_folders(base_path):
    for seq in range(0, 11):
        seq_dir = os.path.join(base_path, f"{seq:02d}")
        if not os.path.isdir(seq_dir):
            print(f"Skipping {seq_dir}")
            continue
        for sub in os.listdir(seq_dir):
            sub_dir = os.path.join(seq_dir, sub)
            if not os.path.isdir(sub_dir):
                continue
            src_file = os.path.join(sub_dir, "source_r.txt")
            tgt_file = os.path.join(sub_dir, "target_r.txt")
            out_file = os.path.join(sub_dir, "corr1toN")
            if not os.path.exists(src_file) or not os.path.exists(tgt_file):
                print(f"Missing files, skipping {sub_dir}")
                continue
            try:
                # Read point clouds without downsampling
                src_pcd = read_txt_point_cloud(src_file)
                tgt_pcd = read_txt_point_cloud(tgt_file)
                print(f"Loaded {sub_dir} successfully, source points: {len(src_pcd.points)}, target points: {len(tgt_pcd.points)}")

                # Compute features
                src_fpfh = compute_fpfh(src_pcd)
                tgt_fpfh = compute_fpfh(tgt_pcd)
                # Match features
                corrs = find_correspondences(src_fpfh, tgt_fpfh)
                # Save results
                write_point_pairs(src_pcd, tgt_pcd, corrs, out_file)
                print(f"Saved point pairs to {out_file}")
            except Exception as e:
                print(f"Error processing {sub_dir}: {e}")

if __name__ == "__main__":
    BASE_PATH = "Your input root directory path"
    process_kitti_folders(BASE_PATH)
