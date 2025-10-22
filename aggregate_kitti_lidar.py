import os
import numpy as np

def load_calibration(calib_file):
    """
    Read calibration matrices from calib.txt and store each key-value pair in a dictionary:
    key: label (e.g., "Tr:"), val: corresponding float array
    """
    calib = {}
    with open(calib_file, 'r') as f:
        for line in f.readlines():
            key, val = line.split(':', 1)
            calib[key.strip()] = np.array([float(x) for x in val.split()])
    return calib

def load_poses(pose_file):
    """
    Read the pose file where each line contains 12 float values (3x4).
    Convert each to a 4x4 homogeneous transformation matrix and append to a list.
    """
    poses = []
    with open(pose_file, 'r') as f:
        for line in f.readlines():
            T_w_cam0 = np.fromstring(line, sep=' ').reshape(3, 4)
            T_w_cam0 = np.vstack((T_w_cam0, [0, 0, 0, 1]))  # Convert to 4x4 matrix
            poses.append(T_w_cam0)
    return poses

def load_lidar_points(lidar_file):
    """
    Read LiDAR raw point cloud (.bin, float32), shape = (-1, 4):
    [x, y, z, intensity]
    """
    return np.fromfile(lidar_file, dtype=np.float32).reshape(-1, 4)

def save_point_cloud_to_file(points, output_file):
    """
    Write the point cloud to a text file:
    - First line: number of points
    - Following lines: x, y, z coordinates per line
    """
    num_points = points.shape[0]
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(f"{num_points}\n")
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")

def aggregate_lidar_frames(sequence_dir, pose_file, calib_file, range_val, hop):
    """
    Aggregate LiDAR point clouds into the world coordinate system to create a global map.
    
    Args:
        sequence_dir: Directory containing raw LiDAR .bin files (.../sequences/XX/velodyne)
        pose_file: Pose file for each frame (.../poses/XX.txt)
        calib_file: Calibration file (.../sequences/XX/calib.txt)
        range_val: Maximum number of frames (e.g., 270 or 600)
        hop: Frame step interval (process every N frames)
        
    Returns:
        map_cloud: numpy.ndarray, shape = (N, 3), the concatenated global point cloud
    """
    # Load calibration matrix
    calib = load_calibration(calib_file)
    # Tr_velo_to_cam: LiDAR -> Camera transformation (4x4)
    Tr = calib['Tr']  # Each Tr line has 12 numbers
    Tr_velo_to_cam = np.vstack((Tr.reshape(3, 4), [0, 0, 0, 1]))
    
    # Load all frame poses (world <- cam0)
    poses = load_poses(pose_file)
    
    # Collect LiDAR files and prepare to transform each into world coordinates
    lidar_files = sorted([
        os.path.join(sequence_dir, f)
        for f in os.listdir(sequence_dir)
        if f.endswith('.bin')
    ])
    
    map_cloud = []  # Store transformed points in world coordinates
    
    # Process every "hop" frame
    for i in range(0, min(range_val, len(lidar_files)), hop):
        lidar_points = load_lidar_points(lidar_files[i])
        # Take (x, y, z) and add a column of ones for homogeneous coordinates (N×4)
        pts_hom = np.hstack((lidar_points[:, :3], np.ones((lidar_points.shape[0], 1))))
        
        # LiDAR -> Camera
        pts_cam = (Tr_velo_to_cam @ pts_hom.T).T   # (N×4)
        # Camera -> World
        pts_world = (poses[i] @ pts_cam.T).T       # (N×4)
        
        # Keep only (x, y, z)
        map_cloud.append(pts_world[:, :3])
    
    # Combine all frames into one large array
    return np.vstack(map_cloud)

def process_all_sequences():
    """
    Process KITTI sequences (00–10) and generate a global (large) aggregated point cloud for each.
    """
    base_input_dir = 'Path to the downloaded raw dataset'
    base_output_dir = 'Output path of the aggregated dataset'
    
    for seq in range(0, 11):  # 00 to 10
        sequence = f"{seq:02d}"
        print(f"Processing sequence {sequence} ...")
        
        # LiDAR folder path
        sequence_dir = os.path.join(
            base_input_dir,
            'data_odometry_velodyne',
            'dataset',
            'sequences',
            sequence,
            'velodyne'
        )
        # Pose file path
        pose_file = os.path.join(
            base_input_dir,
            'data_odometry_poses',
            'dataset',
            'poses',
            f"{sequence}.txt"
        )
        # Calibration file path
        calib_file = os.path.join(
            base_input_dir,
            'data_odometry_calib',
            'dataset',
            'sequences',
            sequence,
            'calib.txt'
        )
        
        # Check file existence
        if not os.path.isdir(sequence_dir):
            print(f"[Skip] LiDAR directory not found: {sequence_dir}")
            continue
        if not os.path.isfile(pose_file):
            print(f"[Skip] Pose file not found: {pose_file}")
            continue
        if not os.path.isfile(calib_file):
            print(f"[Skip] Calibration file not found: {calib_file}")
            continue
        
        # Set range_val depending on sequence
        if sequence == "04":
            range_val = 270
            map_filename = f"aggregated_map_{sequence}_0_270.txt"
        else:
            range_val = 600
            map_filename = f"aggregated_map_{sequence}_0_600.txt"
        
        # Aggregate LiDAR frames
        map_cloud = aggregate_lidar_frames(
            sequence_dir=sequence_dir,
            pose_file=pose_file,
            calib_file=calib_file,
            range_val=range_val,
            hop=10
        )
        
        # Output path: D:/KITTI_UPP/<sequence>/aggregated_map_XX_0_XXX.txt
        output_dir = os.path.join(base_output_dir, sequence)
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, map_filename)
        
        # Save as text file
        save_point_cloud_to_file(map_cloud, output_path)
        print(f"[√] Sequence {sequence} global map point cloud saved to: {output_path}, total points: {map_cloud.shape[0]}")
        print("-" * 50)

if __name__ == "__main__":
    process_all_sequences()
    print("All sequences have been successfully aggregated into large global point clouds.")
