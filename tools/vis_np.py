"""
# .npy文件
xvfb-run -a python tools/vis_np.py occ_train.npy output_occ_train.png

# .npz文件
xvfb-run -a python tools/vis_np.py occ.npz output.png --key occ

# 对比可视化
xvfb-run -a python tools/vis_np.py pred.npz output.png --gt gt.npz


import torch
import numpy as np

occ = torch.randn(200, 200, 16)

np.save('occ.npy', occ.cpu().numpy())
np.savez('occ.npz', occ=occ.cpu().numpy())
"""




import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'
if 'DISPLAY' not in os.environ:
    os.environ['DISPLAY'] = ':99'

import numpy as np
import torch
import open3d as o3d
from pathlib import Path


# 常量定义
FREE_LABEL = 17
VOXEL_SIZE = [0.4, 0.4, 0.4]
POINT_CLOUD_RANGE = [-40, -40, -1, 40, 40, 5.4]

# 颜色映射表 (17个类别)
COLORMAP = np.array([
    [0,   0,   0, 255],      # 0 undefined
    [112, 128, 144, 255],    # 1 barrier
    [220, 20, 60, 255],      # 2 bicycle
    [255, 127, 80, 255],     # 3 bus
    [255, 158, 0, 255],      # 4 car
    [233, 150, 70, 255],     # 5 construction_vehicle
    [255, 61, 99, 255],      # 6 motorcycle
    [0, 0, 230, 255],        # 7 pedestrian
    [47, 79, 79, 255],       # 8 traffic_cone
    [255, 140, 0, 255],      # 9 trailer
    [255, 99, 71, 255],      # 10 truck
    [0, 207, 191, 255],      # 11 driveable_surface
    [175, 0, 75, 255],       # 12 other_flat
    [75, 0, 75, 255],        # 13 sidewalk
    [112, 180, 60, 255],     # 14 terrain
    [222, 184, 135, 255],    # 15 manmade
    [0, 175, 0, 255],        # 16 vegetation
], dtype=np.float32) / 255.0  # 归一化到 [0, 1]


def _to_numpy(data):
    """将tensor或其他格式转换为numpy数组"""
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    elif isinstance(data, np.ndarray):
        return data
    else:
        return np.array(data)


def _voxel2points(voxel, occ_show, voxel_size):
    """
    将体素网格转换为点云
    Args:
        voxel: (Dx, Dy, Dz) 语义标签
        occ_show: (Dx, Dy, Dz) bool mask
        voxel_size: (dx, dy, dz) 体素尺寸
    Returns:
        points: (N, 3) 点坐标
        labels: (N,) 语义标签
    """
    if isinstance(voxel, np.ndarray):
        voxel = torch.from_numpy(voxel)
    if isinstance(occ_show, np.ndarray):
        occ_show = torch.from_numpy(occ_show)
    
    occIdx = torch.where(occ_show)
    points = torch.cat([
        occIdx[0][:, None] * voxel_size[0] + POINT_CLOUD_RANGE[0],
        occIdx[1][:, None] * voxel_size[1] + POINT_CLOUD_RANGE[1],
        occIdx[2][:, None] * voxel_size[2] + POINT_CLOUD_RANGE[2]
    ], dim=1)
    
    return points, voxel[occIdx]


def _voxel_profile(points, voxel_size):
    """
    生成体素的3D box参数
    Args:
        points: (N, 3) 点坐标
        voxel_size: (dx, dy, dz)
    Returns:
        boxes: (N, 7) (x, y, z-dz/2, dx, dy, dz, 0)
    """
    centers = torch.cat([
        points[:, :2],
        points[:, 2][:, None] - voxel_size[2] / 2
    ], dim=1)
    
    wlh = torch.tensor([voxel_size[0], voxel_size[1], voxel_size[2]]).repeat(
        centers.shape[0], 1
    )
    yaw = torch.zeros(centers.shape[0], 1)
    
    return torch.cat([centers, wlh, yaw], dim=1)


def _compute_box_corners(boxes):
    """
    计算3D box的8个角点
    Args:
        boxes: (N, 7) (x, y, z-dz/2, dx, dy, dz, 0)
    Returns:
        corners: (N, 8, 3)
    """
    centers = boxes[:, 0:3].clone()
    sizes = boxes[:, 3:6]
    
    h, w, l = sizes[:, 2], sizes[:, 0], sizes[:, 1]
    centers[:, 2] = centers[:, 2] + h / 2
    
    l = (l / 2).unsqueeze(1)
    w = (w / 2).unsqueeze(1)
    h = (h / 2).unsqueeze(1)
    
    x_corners = torch.cat([-l, l, l, -l, -l, l, l, -l], dim=1)[..., None]
    y_corners = torch.cat([w, w, -w, -w, w, w, -w, -w], dim=1)[..., None]
    z_corners = torch.cat([h, h, h, h, -h, -h, -h, -h], dim=1)[..., None]
    
    corners = torch.cat([x_corners, y_corners, z_corners], dim=2)
    corners[..., 0] += centers[:, 0:1]
    corners[..., 1] += centers[:, 1:2]
    corners[..., 2] += centers[:, 2:3]
    
    return corners


def save_occ_visualization(
    occ,
    save_path,
    mask=None,
    voxel_size=None,
    point_cloud_range=None,
    image_size=(1920, 1080),
    background_color=(1, 1, 1),
    view_params=None,
    show_free=False
):
    """
    将占用网格可视化并保存为图像
    
    Args:
        occ: 占用网格数据，shape (Dx, Dy, Dz)，类型可以是 numpy.ndarray 或 torch.Tensor
             数值范围: 0-16 为语义类别，17为自由空间
        save_path: 保存图像的路径，如 './output.png'
        mask: 可选，bool数组 (Dx, Dy, Dz)，指定哪些体素要显示。默认显示所有非自由空间
        voxel_size: 可选，体素尺寸 [dx, dy, dz]，默认 [0.4, 0.4, 0.4]
        point_cloud_range: 可选，空间范围 [x_min, y_min, z_min, x_max, y_max, z_max]
        image_size: 输出图像尺寸 (width, height)，默认 (1920, 1080)
        background_color: 背景颜色 RGB，默认白色 (1, 1, 1)
        view_params: 可选，视角参数字典，包含 'lookat', 'front', 'up', 'zoom'
        show_free: 是否显示自由空间（类别17），默认False
    
    Returns:
        success: bool，是否保存成功
    
    Example:
        >>> import numpy as np
        >>> occ = np.random.randint(0, 17, (200, 200, 16))
        >>> save_occ_visualization(occ, './test_occ.png')
        >>> 
        >>> # 只显示特定区域
        >>> mask = np.zeros((200, 200, 16), dtype=bool)
        >>> mask[80:120, 80:120, :] = True
        >>> save_occ_visualization(occ, './test_occ_masked.png', mask=mask)
    """
    # 参数处理
    if voxel_size is None:
        voxel_size = VOXEL_SIZE
    if point_cloud_range is None:
        point_cloud_range = POINT_CLOUD_RANGE
    
    # 转换为numpy
    occ = _to_numpy(occ)
    
    # 确保是3D数据
    if occ.ndim != 3:
        raise ValueError(f"occ应该是3D数组，got shape {occ.shape}")
    
    # 创建mask：默认显示所有非自由空间的体素
    if mask is None:
        if show_free:
            mask = np.ones_like(occ, dtype=bool)
        else:
            mask = (occ != FREE_LABEL)
    else:
        mask = _to_numpy(mask).astype(bool)
        if not show_free:
            mask = np.logical_and(mask, occ != FREE_LABEL)
    
    # 检查是否有体素要显示
    if not mask.any():
        print(f"警告: 没有体素需要显示")
        # 创建空白图像
        import cv2
        blank = np.ones((image_size[1], image_size[0], 3), dtype=np.uint8) * 255
        cv2.imwrite(save_path, blank)
        return True
    
    # 转换为点云
    points, labels = _voxel2points(occ, mask, voxel_size)
    
    # 获取颜色
    labels_np = labels.numpy() if isinstance(labels, torch.Tensor) else labels
    colors = COLORMAP[labels_np % len(COLORMAP)][:, :3]  # 只要RGB
    
    # 创建体素边界框
    boxes = _voxel_profile(points, voxel_size)
    corners = _compute_box_corners(boxes)
    
    # 创建边的连接关系
    edges = torch.tensor([
        [0, 1], [1, 2], [2, 3], [3, 0],  # 顶面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 底面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 竖边
    ])
    n_boxes = corners.shape[0]
    bases = torch.arange(0, n_boxes * 8, 8)
    edges = edges.unsqueeze(0).repeat(n_boxes, 1, 1) + bases[:, None, None]
    
    # 创建Open3D可视化器
    vis = o3d.visualization.Visualizer()
    try:
        vis.create_window(
            visible=False,
            width=image_size[0],
            height=image_size[1]
        )
    except Exception as e:
        print(f"错误: 无法创建渲染窗口: {e}")
        print("提示: 请在服务器上使用 xvfb-run 运行此脚本")
        print("  xvfb-run -a -s '-screen 0 1920x1080x24' python your_script.py")
        return False
    
    # 添加点云（体素）
    pcd = o3d.geometry.PointCloud()
    points_np = points.numpy() if isinstance(points, torch.Tensor) else points
    pcd.points = o3d.utility.Vector3dVector(points_np)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # 创建体素网格
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
        pcd, voxel_size=voxel_size[0]
    )
    vis.add_geometry(voxel_grid)
    
    # 添加体素边界线
    line_set = o3d.geometry.LineSet()
    corners_np = corners.numpy() if isinstance(corners, torch.Tensor) else corners
    edges_np = edges.numpy() if isinstance(edges, torch.Tensor) else edges
    line_set.points = o3d.utility.Vector3dVector(corners_np.reshape(-1, 3))
    line_set.lines = o3d.utility.Vector2iVector(edges_np.reshape(-1, 2))
    line_set.paint_uniform_color((0, 0, 0))
    vis.add_geometry(line_set)
    
    # 添加坐标系
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=2.0, origin=[0, 0, 0]
    )
    vis.add_geometry(coord_frame)
    
    # 设置视角
    view_control = vis.get_view_control()
    if view_control is not None:
        if view_params is None:
            # 默认视角参数（俯视45度）
            view_params = {
                'lookat': np.array([0, 0, 2]),
                'front': np.array([-0.5, -0.3, 0.8]),
                'up': np.array([0, 0, 1]),
                'zoom': 0.5
            }
        
        try:
            view_control.set_lookat(view_params['lookat'])
            view_control.set_front(view_params['front'])
            view_control.set_up(view_params['up'])
            view_control.set_zoom(view_params['zoom'])
        except:
            pass
    
    # 设置渲染选项
    render_option = vis.get_render_option()
    if render_option is not None:
        render_option.background_color = np.asarray(background_color)
        render_option.line_width = 3.0
    
    # 更新渲染
    try:
        vis.poll_events()
        vis.update_renderer()
    except:
        pass
    
    # 截图保存
    try:
        # 确保保存目录存在
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # 截图
        image = vis.capture_screen_float_buffer(do_render=True)
        image_np = np.asarray(image)
        image_np = (image_np * 255).astype(np.uint8)
        
        # BGR转换（OpenCV格式）
        import cv2
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, image_bgr)
        
        print(f"✓ 可视化已保存到: {save_path}")
        success = True
    except Exception as e:
        print(f"✗ 保存失败: {e}")
        success = False
    finally:
        vis.destroy_window()
    
    return success


def save_occ_comparison(
    pred_occ,
    gt_occ,
    save_path,
    mask=None,
    voxel_size=None,
    image_size=(1920, 1080)
):
    """
    并排显示预测和GT的对比可视化
    
    Args:
        pred_occ: 预测的占用网格 (Dx, Dy, Dz)
        gt_occ: Ground truth占用网格 (Dx, Dy, Dz)
        save_path: 保存路径
        mask: 可选，显示mask
        voxel_size: 体素尺寸
        image_size: 输出图像尺寸
    
    Returns:
        success: bool
    """
    import cv2
    
    if voxel_size is None:
        voxel_size = VOXEL_SIZE
    
    # 生成临时文件
    import tempfile
    temp_dir = tempfile.mkdtemp()
    pred_path = os.path.join(temp_dir, 'pred.png')
    gt_path = os.path.join(temp_dir, 'gt.png')
    
    # 分别保存
    success1 = save_occ_visualization(pred_occ, pred_path, mask, voxel_size, image_size=image_size)
    success2 = save_occ_visualization(gt_occ, gt_path, mask, voxel_size, image_size=image_size)
    
    if success1 and success2:
        # 拼接图像
        pred_img = cv2.imread(pred_path)
        gt_img = cv2.imread(gt_path)
        
        # 添加标签
        cv2.putText(pred_img, 'Prediction', (50, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        cv2.putText(gt_img, 'Ground Truth', (50, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        
        # 水平拼接
        combined = np.hstack([pred_img, gt_img])
        
        # 保存
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        cv2.imwrite(save_path, combined)
        print(f"✓ 对比可视化已保存到: {save_path}")
        
        # 清理临时文件
        import shutil
        shutil.rmtree(temp_dir)
        return True
    
    return False


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='可视化占用网格')
    parser.add_argument('input', help='输入的numpy文件路径 (.npy 或 .npz)')
    parser.add_argument('output', help='输出图像路径 (.png)')
    parser.add_argument('--key', default='occ', help='npz文件中的key，默认为occ')
    parser.add_argument('--gt', default=None, help='可选的GT文件路径，用于对比')
    parser.add_argument('--gt-key', default='occ', help='GT npz文件中的key')
    parser.add_argument('--mask', default=None, help='可选的mask文件路径')
    parser.add_argument('--mask-key', default='mask', help='mask npz文件中的key')
    args = parser.parse_args()
    
    # 读取occ数据
    if args.input.endswith('.npy'):
        occ = np.load(args.input)
    elif args.input.endswith('.npz'):
        data = np.load(args.input)
        occ = data[args.key]
    else:
        raise ValueError("输入文件必须是 .npy 或 .npz 格式")
    
    print(f"读取占用数据: {occ.shape}, dtype={occ.dtype}")
    
    # 读取mask（如果提供）
    mask = None
    if args.mask:
        if args.mask.endswith('.npy'):
            mask = np.load(args.mask)
        elif args.mask.endswith('.npz'):
            mask = np.load(args.mask)[args.mask_key]
    
    # 读取GT（如果提供）
    if args.gt:
        if args.gt.endswith('.npy'):
            gt_occ = np.load(args.gt)
        elif args.gt.endswith('.npz'):
            gt_occ = np.load(args.gt)[args.gt_key]
        
        print(f"读取GT数据: {gt_occ.shape}")
        save_occ_comparison(occ, gt_occ, args.output, mask=mask)
    else:
        save_occ_visualization(occ, args.output, mask=mask)

