import torch
import numpy as np
import pytorch3d.ops as torch3d_ops

intrinsics = [744.1941374020314, 744.0549014118196, 626.9077087301976, 357.6708810293691]
fx, fy, cx, cy = intrinsics


def depth_to_pointcloud(depth, color, fx, fy, cx, cy):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    u = u.astype(np.float32)
    v = v.astype(np.float32)

    z = depth.copy()
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    # filter points
    xyz = np.stack((x, y, z), axis=-1)
    valid_mask = (x>-0.25)&(x<0.25) & (z>0.7)&(z<1.1)
    points = xyz[valid_mask]
    rgb = color[valid_mask]
    
    return points, rgb

def farthest_point_sampling(points, num_points=1024, use_cuda=True):
    K = [num_points]
    if use_cuda:
        points = torch.from_numpy(points).cuda()
        sampled_points, indices = torch3d_ops.sample_farthest_points(points=points.unsqueeze(0), K=K)
        sampled_points = sampled_points.squeeze(0)
        sampled_points = sampled_points.cpu().numpy()
    else:
        points = torch.from_numpy(points)
        sampled_points, indices = torch3d_ops.sample_farthest_points(points=points.unsqueeze(0), K=K)
        sampled_points = sampled_points.squeeze(0)
        sampled_points = sampled_points.numpy()

    return sampled_points, indices

def preprocess_point_cloud(points, use_cuda=True):
    num_points = 1024  

    points_xyz = points[..., :3]
    points_xyz, sample_indices = farthest_point_sampling(points_xyz, num_points, use_cuda)
    sample_indices = sample_indices.cpu()
    points_rgb = points[sample_indices.squeeze(), 3:]
    points = np.hstack((points_xyz, points_rgb))
    return points
   
def preproces_image(image, crop_start=(0, 200), crop_size=None):
    img_size = 256
    x, y = crop_start
    if crop_size is None:
        crop_size = min(image.shape[0] - x, image.shape[1] - y)
        
    # image = image[x : x + crop_size, y : y + crop_size]
    image = image.astype(np.float32) # 可视化不出图片
    image = torch.from_numpy(image).cuda()
    # image = image.permute(2, 0, 1) # HxWx4 -> 4xHxW
    # image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    # image = image.permute(1, 2, 0) # 4xHxW -> HxWx4
    image = image.cpu().numpy()
    return image


def create_point_cloud(rgb_image: np.ndarray, depth_image: np.ndarray):
    obs_image = preproces_image(rgb_image)             # (1080, 1080, 3)
    obs_depth = preproces_image(depth_image) / 1000.0  # (1080, 1080)
    obs_pcd, obs_pcdcolor = depth_to_pointcloud(obs_depth, obs_image, fx, fy, cx, cy)
    obs_pointcloud = np.concatenate([obs_pcd, obs_pcdcolor], axis=-1)
    obs_pointcloud = preprocess_point_cloud(obs_pointcloud, use_cuda=True)


    return obs_pointcloud



