import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
import open3d as o3d
from tqdm import tqdm
import os
import open3d.core as o3c
pitch = np.linspace(-2,2,21)
yaw = np.linspace(-2,2,21)
roll = np.linspace(-4,-4.4,5)
K = np.array([[453.98687744140625, 0.0, 379.27947998046875],
        [ 0.0, 453.9375915527344, 244.04734802246094], 
        [ 0.0, 0.0, 1.0]])
dist_coeffs = np.array([4.414926052093506, 9.521698951721191, -8.887029252946377e-05, 0.00037317644455470145, 0.1719183623790741, 4.366901874542236, 9.324746131896973, 0.5624719858169556])
image_path = 'path/to/instances'
lidar_path ='path/to/lidar'
save_path = 'path/to/lidar_instances'

os.makedirs(save_path, exist_ok=True)
for root, dir, files in os.walk(image_path):
    for file in files: 
        if file.endswith('.json'):
            continue
        print(file)
        
        image_file = os.path.join(image_path, file)
        i = int(file.split('_')[-1].split('.')[0])
        lidar_file = os.path.join(lidar_path,f'lidar_{i:06d}.ply')
        save_file = os.path.join(save_path,f'lidarimage_{i:06d}.png')
        save_lidar = os.path.join(save_path,f'lidar_cls_{i:06d}.ply')
        rot_mtx = np.array([[ 0.9998416 ,  0.01745241, -0.00349012, -0.08318879],
                            [-0.00514731,  0.09583115, -0.9953843 , -0.08937605],
                            [-0.01703739,  0.99524459,  0.09590581, -0.05373869],
                            [ 0.        ,  0.        ,  0.        ,  1.        ]])   #pitch = 1, yaw = -0.2, roll = -5.5
        rvec, _ = cv2.Rodrigues(rot_mtx[:3,:3])
        tvec = np.array(rot_mtx[3,:3])


        pcd = o3d.io.read_point_cloud(lidar_file)
        points_3d = np.asarray(pcd.points)
        points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, K, dist_coeffs)
        points_2d = points_2d.reshape(-1, 2)
        image = cv2.imread(image_file)

        H, W = np.shape(image)[0], np.shape(image)[1]
        z_buffer = np.full((H, W), np.inf)
        dot_extend=1
        labels = []
        label_img = image.copy()
        print(lidar_file)
        for (u, v), (x,z, y) in zip(points_2d, points_3d):
            u = int(round(u))
            v = int(round(v))

            if 0 <= u < W and 0 <= v < H :#and z > 0:
                labels.append(label_img[v,u,0])
                if z < z_buffer[v, u]:
                    z_buffer[v, u] = z
                    depth_norm = min(np.log1p(z) / np.log1p(max(points_3d[:,1])), 1.0)      
                    color = (
                        int(255 * (1 - depth_norm)),
                        int(255 * depth_norm),
                        0
                    )
                    
                    image[v-dot_extend:v+dot_extend, u-dot_extend:u+dot_extend] = color
        pcd_new = o3d.t.io.read_point_cloud(lidar_file)
        pcd_new.point['class_id'] = o3c.Tensor(np.array(labels).reshape(-1, 1), dtype=o3c.int32)
        o3d.t.io.write_point_cloud(save_lidar, pcd_new)
