import os
import zarr
import pickle
from tqdm import tqdm
import numpy as np
import torch
import pytorch3d.ops as torch3d_ops
import torchvision
from termcolor import cprint
import re
import time
from natsort import natsorted

import numpy as np
import torch
import pytorch3d.ops as torch3d_ops
import torchvision
import socket
import pickle

# cx = cx-200 fx*s fy*s
# s = 256/720 = 0.35555555555555557
# intrinsics: [744.1941374020314, 744.0549014118196, 626.9077087301976, 357.6708810293691] 源
# intrinsics = [744.1941374020314, 744.0549014118196, 426.9077087301976, 357.6708810293691] 裁剪
intrinsics = [744.1941374020314, 744.0549014118196, 426.9077087301976, 357.6708810293691]
fx, fy, cx, cy = intrinsics
WORK_SPACE = [
    [-0.27, 0.23],
    [0.0, 0.1],
    [0.5, 2.0]
]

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
    valid_mask = (x > -0.27) & (x < 0.23) & (y > 0.1) & (y < 0.3) & (z > 0.0) & (z < 2.0) 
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
        
    image = image[x : x + crop_size, y : y + crop_size]
    image = image.astype(np.float32) # 可视化不出图片
    image = torch.from_numpy(image).cuda()
    # image = image.permute(2, 0, 1) # HxWx4 -> 4xHxW
    # image = torchvision.transforms.functional.resize(image, (img_size, img_size))
    # image = image.permute(1, 2, 0) # 4xHxW -> HxWx4
    image = image.cpu().numpy()
    return image


expert_data_path = '/mnt/nodestor/ws/GS/3D-Diffusion-Policy/Data'
save_data_path = '/mnt/nodestor/ws/GS/3D-Diffusion-Policy/Data.zarr'
demo_dirs = [os.path.join(expert_data_path, d) for d in os.listdir(expert_data_path) if os.path.isdir(os.path.join(expert_data_path, d))]
demo_dirs = natsorted(demo_dirs)

img_arrays = []
action_arrays = []
point_cloud_arrays = []
depth_arrays = []
state_arrays = []
episode_ends_arrays = []

if os.path.exists(save_data_path):
    cprint('Data already exists at {}'.format(save_data_path), 'red')
    cprint("If you want to overwrite, delete the existing directory first.", "red")
    cprint("Do you want to overwrite? (y/n)", "red")
    user_input = 'y'
    if user_input == 'y':
        cprint('Overwriting {}'.format(save_data_path), 'red')
        os.system('rm -rf {}'.format(save_data_path))
    else:
        cprint('Exiting', 'red')
        exit()
os.makedirs(save_data_path, exist_ok=True)

total_count = 0

for demo_dir in tqdm(demo_dirs, desc="Processing demos", total=len(demo_dirs)):
    cprint('Processing {}'.format(demo_dir), 'green')
    npz_files = [f for f in os.listdir(demo_dir) if f.endswith('.npz')]
    npz_files = natsorted(npz_files)
    
    demo_length = len(npz_files)
    
    current_img = []
    current_action = []
    current_pointcloud = []
    current_depth = []
    current_state = []
    
    for filename in tqdm(npz_files, desc="Processing steps", leave=False):
        data = np.load(os.path.join(demo_dir, filename))
        
        obs_image = data['/camera_02/color/image_raw'] # /camera_02/color
        obs_depth = data['/camera_02/depth/image_raw']
        robot_state = data['joint_position'] # joint_velocity
        robot_state[-2:] = 1.0 if robot_state[-1] < 0.038 else 0.0
        action = data['ee_position']

        obs_image = preproces_image(obs_image)                      # [256, 256, 3]
        obs_depth = preproces_image(obs_depth).squeeze(-1) / 1000.0 # [256, 256]

        obs_pcd, obs_pcdcolor = depth_to_pointcloud(obs_depth, obs_image, fx, fy, cx, cy)
        obs_pointcloud = np.concatenate([obs_pcd, obs_pcdcolor], axis=-1)
        obs_pointcloud = preprocess_point_cloud(obs_pointcloud, use_cuda=True)

        current_img.append(obs_image)
        current_action.append(action)
        current_pointcloud.append(obs_pointcloud)
        current_depth.append(obs_depth)
        current_state.append(robot_state)

    img_arrays.extend(current_img)
    action_arrays.extend(current_action)
    point_cloud_arrays.extend(current_pointcloud)
    depth_arrays.extend(current_depth)
    state_arrays.extend(current_state)

    total_count += demo_length
    episode_ends_arrays.append(total_count)



# create zarr file
zarr_root = zarr.group(save_data_path)
zarr_data = zarr_root.create_group('data')
zarr_meta = zarr_root.create_group('meta')

img_arrays = np.stack(img_arrays, axis=0)
if img_arrays.shape[1] == 3: # make channel last
    img_arrays = np.transpose(img_arrays, (0,2,3,1))
point_cloud_arrays = np.stack(point_cloud_arrays, axis=0)
depth_arrays = np.stack(depth_arrays, axis=0)
action_arrays = np.stack(action_arrays, axis=0)
state_arrays = np.stack(state_arrays, axis=0)
episode_ends_arrays = np.array(episode_ends_arrays)

compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
img_chunk_size = (100, img_arrays.shape[1], img_arrays.shape[2], img_arrays.shape[3])
point_cloud_chunk_size = (100, point_cloud_arrays.shape[1], point_cloud_arrays.shape[2])
depth_chunk_size = (100, depth_arrays.shape[1], depth_arrays.shape[2])
if len(action_arrays.shape) == 2:
    action_chunk_size = (100, action_arrays.shape[1])
elif len(action_arrays.shape) == 3:
    action_chunk_size = (100, action_arrays.shape[1], action_arrays.shape[2])
else:
    raise NotImplementedError
zarr_data.create_dataset('img', data=img_arrays, chunks=img_chunk_size, dtype='uint8', overwrite=True, compressor=compressor)
zarr_data.create_dataset('point_cloud', data=point_cloud_arrays, chunks=point_cloud_chunk_size, dtype='float64', overwrite=True, compressor=compressor)
zarr_data.create_dataset('depth', data=depth_arrays, chunks=depth_chunk_size, dtype='float64', overwrite=True, compressor=compressor)
zarr_data.create_dataset('action', data=action_arrays, chunks=action_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
zarr_data.create_dataset('state', data=state_arrays, chunks=(100, state_arrays.shape[1]), dtype='float32', overwrite=True, compressor=compressor)
zarr_meta.create_dataset('episode_ends', data=episode_ends_arrays, chunks=(100,), dtype='int64', overwrite=True, compressor=compressor)

# print shape
cprint(f'img shape: {img_arrays.shape}, range: [{np.min(img_arrays)}, {np.max(img_arrays)}]', 'green')
cprint(f'point_cloud shape: {point_cloud_arrays.shape}, range: [{np.min(point_cloud_arrays)}, {np.max(point_cloud_arrays)}]', 'green')
cprint(f'depth shape: {depth_arrays.shape}, range: [{np.min(depth_arrays)}, {np.max(depth_arrays)}]', 'green')
cprint(f'action shape: {action_arrays.shape}, range: [{np.min(action_arrays)}, {np.max(action_arrays)}]', 'green')
cprint(f'state shape: {state_arrays.shape}, range: [{np.min(state_arrays)}, {np.max(state_arrays)}]', 'green')
cprint(f'episode_ends shape: {episode_ends_arrays.shape}, range: [{np.min(episode_ends_arrays)}, {np.max(episode_ends_arrays)}]', 'green')
cprint(f'total_count: {total_count}', 'green')
cprint(f'Saved zarr file to {save_data_path}', 'green')

