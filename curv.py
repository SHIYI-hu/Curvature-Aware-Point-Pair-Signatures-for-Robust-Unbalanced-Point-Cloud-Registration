import os
import numpy as np
import open3d as o3d

# -------------------- Curvature-based Keypoint Detection --------------------
def detect_curvature_keypoints(pcd,
                              voxel_size=0.02,
                              curvature_radius=0.8,
                              max_nn=30,
                              curvature_threshold=0.1,
                              nms_radius=0.05):
    """Detect keypoints based on curvature extrema."""
    processed_pcd = pcd.voxel_down_sample(voxel_size)
    
    # Estimate covariance matrices
    processed_pcd.estimate_covariances(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=curvature_radius,
            max_nn=max_nn)
    )

    # Compute curvature from eigenvalues
    curvatures = []
    for cov in processed_pcd.covariances:
        eigenvalues, _ = np.linalg.eigh(cov)
        curvature = eigenvalues[0] / (np.sum(eigenvalues) + 1e-8)
        curvatures.append(curvature)
    curvatures = np.array(curvatures)
    
    # Select candidate keypoints
    candidate_mask = curvatures > curvature_threshold
    candidate_indices = np.where(candidate_mask)[0].tolist()
    
    # Non-maximum suppression
    key_indices = []
    kdtree = o3d.geometry.KDTreeFlann(processed_pcd)
    for idx in candidate_indices:
        [k, neighbors, _] = kdtree.search_radius_vector_3d(
            processed_pcd.points[idx], nms_radius)
        if curvatures[idx] == np.max(curvatures[neighbors]):
            key_indices.append(idx)
    
    return processed_pcd.select_by_index(key_indices)

# -------------------- File Processing Functions --------------------
def load_txt_to_pcd(txt_path):
    """Load a point cloud from a .txt file."""
    with open(txt_path, 'r') as f:
        lines = f.readlines()[1:]  # Skip the first line (number of points)
    
    points = []
    for line in lines:
        coords = line.strip().split()
        if len(coords) >= 3:
            points.append([float(coords[0]), float(coords[1]), float(coords[2])])
    
    pcd = o3d.geometry.PointCloud()
    if points:
        pcd.points = o3d.utility.Vector3dVector(np.array(points))
    return pcd

def save_keypoints(keypoints, output_path):
    """Save detected keypoints to a file."""
    points = np.asarray(keypoints.points) if keypoints else np.empty((0, 3))
    np.savetxt(output_path, points, fmt='%.6f')

# -------------------- Main Processing Function --------------------
def process_dataset(base_path, sequences):
    """Process dataset sequences for curvature-based keypoint detection."""
    for seq in sequences:
        seq_folder = os.path.join(base_path, f"{seq:02d}")
        if not os.path.exists(seq_folder):
            print(f"Skipping non-existent sequence: {seq_folder}")
            continue

        for sub_dir in os.listdir(seq_folder):
            sub_dir_path = os.path.join(seq_folder, sub_dir)
            if not os.path.isdir(sub_dir_path):
                continue

            for prefix in ['source point cloud file']:
                input_file = os.path.join(sub_dir_path, f"{prefix}.txt")
                output_file = os.path.join(sub_dir_path, f"{prefix}_r.txt")
                
                if not os.path.exists(input_file):
                    continue
                
                try:
                    print(f"Processing: {input_file}")
                    pcd = load_txt_to_pcd(input_file)
                    if len(pcd.points) == 0:
                        print("  Empty input point cloud. Saving empty file.")
                        np.savetxt(output_file, np.empty((0, 3)))
                        continue
                    
                    keypoints = detect_curvature_keypoints(
                        pcd,
                        voxel_size=0.15,
                        curvature_radius=0.8,
                        curvature_threshold=0.33,
                        nms_radius=0.2
                    )
                    
                    # Print the number of detected keypoints
                    kp_count = len(keypoints.points)
                    print(f"  Number of detected keypoints: {kp_count}")
                    
                    save_keypoints(keypoints, output_file)
                    print(f"Saved: {output_file}")

                except Exception as e:
                    print(f"Processing failed: {str(e)}")
                    np.savetxt(output_file, np.empty((0, 3)))

if __name__ == "__main__":
    # Configuration
    DATA_ROOT = "Your input root directory path"  # Modify to your actual dataset path
    TARGET_SEQUENCES = range( 0,10 )  # Example: process sequences 00–10
    
    # Run the program
    process_dataset(DATA_ROOT, TARGET_SEQUENCES)
