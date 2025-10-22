"""
README for LiDAR Point Cloud Aggregation and Registration Dataset Generation

Author: Xinhang Hu
Date: 2025-10
Email: 2024132040@chd.edu.cn

------------------------------------------------------
Project Title: KITTI LiDAR Point Cloud Aggregation and Registration Data Generation
------------------------------------------------------
This project is designed to process the KITTI Odometry Benchmark dataset (https://www.cvlibs.net/datasets/kitti/eval_odometry.php). It performs multi-frame LiDAR point cloud aggregation by transforming each frame’s LiDAR data into the world coordinate system using calibration and pose information. The result is a set of globally registered large-scale point clouds.

By controlling the number of frames used in aggregation, you can generate *imbalanced point cloud pairs* (e.g., large vs. small maps). After manually adding a rotation and translation matrix, these become numerous point cloud pairs suitable for registration algorithms (ICP, FGR, deep registration, etc.).

------------------------------------------------------
Download the following datasets from the KITTI official website:
- **data_odometry_velodyne**: Raw LiDAR .bin files
- **data_odometry_poses**: Pose files for each frame
- **data_odometry_calib**: Calibration files

Expected directory structure:
```
<data_root>/
├── data_odometry_velodyne/
│   └── dataset/sequences/00/velodyne/*.bin
├── data_odometry_poses/
│   └── dataset/poses/00.txt
└── data_odometry_calib/
    └── dataset/sequences/00/calib.txt
```

------------------------------------------------------
Dependencies:
- Python 3.8+
- NumPy >= 1.18
- Open3D >= 0.17

Installation:
```bash
pip install numpy open3d
```

------------------------------------------------------
Usage:
### Aggregation Script (`aggregate_kitti_lidar.py`)
This script generates global LiDAR point clouds by merging multiple frames.

Modify paths:
```python
base_input_dir = 'Your input root directory path '
base_output_dir = 'Your output root directory path '
```
Run:
```bash
python aggregate_kitti_lidar.py
```
It will:
- Load calibration and pose data
- Read LiDAR .bin files every *hop* frames
- Transform points into world coordinates
- Aggregate them into a global map

Outputs are saved as text files:
```
Your input root directory path/
├── 00/aggregated_map_00_0_600.txt
├── 01/aggregated_map_01_0_600.txt
└── ...
```
Each file format:
```
<num_points>
x1 y1 z1
x2 y2 z2
...
```

------------------------------------------------------
Script Descriptions:
### 1. **Curvature-Based Keypoint Detection (`curv.py`)** 【18†source】
Detects salient points based on local surface curvature. Steps include:
- Downsampling via voxel grid
- Covariance estimation and eigenvalue decomposition
- Curvature calculation and thresholding
- Non-maximum suppression to retain only strong responses

Output: keypoints saved as `source_r.txt` in each subfolder.

### 2. **One-to-Many Point Pair Matching (`fpfh_corr.py`)** 【19†source】
Computes FPFH features from two point clouds and finds top-k correspondences.
- Computes normals and FPFH descriptors
- Uses KDTree nearest-neighbor search to find multiple matches per point
- Saves matched pairs `(x1, y1, z1, x2, y2, z2)` into `corr_H3D_1to20.txt`

### 3. **Pair Filtering and Post-processing (`pair_filter.py`)** 【20†source】
Handles the filtering and refinement of candidate correspondences:
- Splits correspondence files into two clouds
- Invokes an external executable for scoring and filtering
- Truncates, reformats, and filters pairs to retain only overlapping ones
- Produces the final refined point pair file `select_corr_1to10.txt`

------------------------------------------------------
 Extended Workflow:
1. Use **`aggregate_kitti_lidar.py`** to generate large and small LiDAR maps.
2. Apply **`curv.py`** to extract high-curvature keypoints.
3. Use **`fpfh_corr.py`** to generate one-to-many feature correspondences.
4. Run **`pair_filter.py`** to refine and filter matched pairs using geometric and feature-based criteria.

After manual application of rotation and translation matrices, the resulting dataset will contain a large number of diverse registration pairs for alignment evaluation.

------------------------------------------------------
"""
