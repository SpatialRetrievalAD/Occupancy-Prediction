import os
import pickle
import sys

import numpy as np
from tqdm import tqdm

# 确保 nuscenes-devkit 和 nuscenes-geoext 已经安装
try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes_geoext.nugeo import NuScenesGeoExt
except ImportError as e:
    print(f"Error: Required libraries not found. Please run 'pip install nuscenes-devkit nuscenes-geoext'")
    print(f"Original error: {e}")
    sys.exit(1)

# ============================ CONFIGURATION ============================
# 请根据你的环境修改以下路径

# 1. nuScenes 完整数据集的根目录
NUSCENES_ROOT = 'data/nuscenes'

# 2. StreetSatData (GeoExt) 数据集的根目录
GEOEXT_DATAROOT = '/inspire/hdd/project/wuliqifa/public/zhangchenhe/Datasets/StreetSatData-V1.1'

# 3. 你想要修改的 .pkl 文件的完整路径
#    例如: '/path/to/your/data/nuscenes/nusc_infos_temporal_train.pkl'
#    你可以处理 train.pkl, val.pkl, test.pkl 等
PKL_FILE_PATH = 'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl'

# 4. 对应于 .pkl 文件的数据集版本
#    - 对于 train/val sets: 'v1.0-trainval'
#    - 对于 test set: 'v1.0-test'
#    - 对于 mini set: 'v1.0-mini'
NUSCENES_VERSION = 'v1.0-trainval'

# =======================================================================


def main():
    """
    主函数，用于加载 pkl 文件，添加地理扩展数据，并保存回去。
    """
    print("--- GeoExt Data Augmentation Script ---")

    # 检查路径是否存在
    if not os.path.exists(PKL_FILE_PATH):
        print(f"Error: PKL file not found at '{PKL_FILE_PATH}'")
        return
    if not os.path.exists(NUSCENES_ROOT):
        print(f"Error: nuScenes root not found at '{NUSCENES_ROOT}'")
        return
    if not os.path.exists(GEOEXT_DATAROOT):
        print(f"Error: GeoExt dataroot not found at '{GEOEXT_DATAROOT}'")
        return

    # --- 1. 加载 SDK 和数据 ---
    print(f"Loading nuScenes dataset (version: {NUSCENES_VERSION})...")
    nusc = NuScenes(version=NUSCENES_VERSION, dataroot=NUSCENES_ROOT, verbose=True)
    nugeo = NuScenesGeoExt(dataroot=NUSCENES_ROOT, version=NUSCENES_VERSION, geoext_dataroot=GEOEXT_DATAROOT)
    print("SDKs loaded successfully.")

    print(f"Loading info file from: {PKL_FILE_PATH}")
    with open(PKL_FILE_PATH, 'rb') as f:
        data = pickle.load(f)

    if 'infos' not in data:
        print(f"Error: The .pkl file does not contain an 'infos' key. Please check the file format.")
        return
        
    infos = data['infos']
    print(f"Found {len(infos)} samples to process.")

    camera_types = [
        'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT', 'CAM_BACK_LEFT'
    ]

    # --- 2. 遍历并添加新字段 ---
    
    failed_count = 0
    for info in tqdm(infos, desc="Augmenting samples"):
        sample_token = info['token']
        sample = nusc.get('sample', sample_token)
        lidar_token = sample['data']['LIDAR_TOP']
        sd_rec = nusc.get('sample_data', lidar_token)

        # ------------------- 你的核心逻辑开始 -------------------
        # Collect streetview data paths
        info['streetview'] = {}
        for cam in camera_types:
            cam_token = sample['data'][cam]
            streetview_path = os.path.join(
                GEOEXT_DATAROOT,
                'streetview/cams',
                sample['token'],  # 使用 sample_token 作为子目录
                f'{cam_token}.jpg'
            )
            if os.path.exists(streetview_path):
                streetview_entry = {
                    'data_path': streetview_path,
                    'token': cam_token,
                    'available': True
                }
                # 注入街景相机内外参
                try:
                    K = nugeo.get("streetview_intrinsic", cam_token)
                    E = nugeo.get("streetview_extrinsic", cam_token)
                    streetview_entry['K'] = np.asarray(K, dtype=np.float32)
                    streetview_entry['extrinsic'] = np.asarray(E, dtype=np.float32)
                    if hasattr(nugeo, 'streetview_size'):
                        w, h = nugeo.streetview_size
                        streetview_entry['size'] = (int(w), int(h))
                except Exception as e:
                    # 如果获取失败，打印警告但继续
                    # print(f"\nWarning: Failed to get streetview geometry for cam {cam} (token: {cam_token}): {e}")
                    pass
                info['streetview'][cam] = streetview_entry
            else:
                failed_count += 1
                info['streetview'][cam] = {'available': False, 'token': cam_token}
                print(f"\nWarning: Streetview image not found for cam {cam} at path: {streetview_path}")
        
        # Collect satellite data path
        ego_pose_token = sd_rec['ego_pose_token']
        satellite_path = os.path.join(
            GEOEXT_DATAROOT,
            'sat_slice',
            f"{sample['token']}.png"
        )
        if os.path.exists(satellite_path):
            sat_entry = {
                'data_path': satellite_path,
                'token': ego_pose_token,
                'available': True,
                'size': (400, 400)
            }
            # 注入像素到自车坐标系的仿射变换矩阵
            try:
                W, H = sat_entry['size']
                s = 0.15  # meter per pixel
                cx, cy = W / 2.0, H / 2.0
                # 从像素 (u,v,1) 到自车 (x,y,1) 的变换
                # x_ego = s*cy - s*v  (前向)
                # y_ego = s*cx - s*u  (左向)
                M = np.array([[s,   0.0, -s * cx],
                        [0.0, -s,  s * cy], 
                        [0.0, 0.0, 1.0]], dtype=np.float32),
                sat_entry['pix2ego'] = M
            except Exception:
                pass
            info['satellite'] = sat_entry
        else:
            info['satellite'] = {'available': False, 'token': ego_pose_token}
        # -------------------- 你的核心逻辑结束 --------------------

    data['infos'] = infos

    # --- 3. 保存修改后的数据 ---
    print(f"\nSaving augmented data back to: {PKL_FILE_PATH}")
    print(f"Total missing streetview images: {failed_count}")
    # **强烈建议**: 在覆盖前备份原始文件
    # import shutil
    # shutil.copy(PKL_FILE_PATH, PKL_FILE_PATH + '.bak')
    # print("Original file backed up to " + PKL_FILE_PATH + '.bak')
    
    with open(PKL_FILE_PATH, 'wb') as f:
        pickle.dump(data, f)
        
    print("Process completed successfully!")


if __name__ == '__main__':
    # 强烈建议: 在运行前备份你的 .pkl 文件！
    # 例如：cp nusc_infos_temporal_train.pkl nusc_infos_temporal_train.pkl.bak
    main()