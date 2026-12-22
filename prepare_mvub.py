import torch
import pickle as pkl
import math
import os
import random
import argparse
import numpy as np
import open3d as o3d
from collections import Counter
import os
from sklearn.neighbors import KDTree
from sklearn.model_selection import train_test_split


def normalize_pcd(xyzs):
    '''
     normalize xyzs to [0,1], keep ratio unchanged
    '''
    shift = np.mean(xyzs, axis=0)
    xyzs -= shift
    max_coord, min_coord = np.max(xyzs), np.min(xyzs)
    xyzs = xyzs - min_coord
    xyzs = xyzs / (max_coord - min_coord)
    meta_data = {}
    meta_data['shift'] = shift
    meta_data['max_coord'] = max_coord
    meta_data['min_coord'] = min_coord
    return xyzs, meta_data


def generate_path_list(pcd_dir, output_dir, test_size=0.3, val_size=0.15):
    pcd_paths = [os.path.join(pcd_dir, p) + '\n' for p in os.listdir(pcd_dir) if p.endswith('.ply')]
    train_paths, test_paths = train_test_split(pcd_paths, test_size=test_size)
    test_paths, val_paths = train_test_split(test_paths, test_size=val_size / (1 - test_size))
    
    for mode, paths in zip(['train', 'val', 'test'], [train_paths, val_paths, test_paths]):
        with open(os.path.join(output_dir, f'{mode}.txt'), 'w') as f:
            f.writelines(paths)


def divide_cube(xyzs, attribute, map_size=100, cube_size=10, min_num=100, max_num=30000):
    output_points = {}
    xyzs, meta_data = normalize_pcd(xyzs)  # 归一化点云

    map_xyzs = xyzs * map_size
    xyzs = np.floor(map_xyzs).astype('float32')
    label = np.zeros(xyzs.shape[0], dtype=int) - 1

    cubes = {}
    for idx, p in enumerate(xyzs):
        tuple_cube_idx = tuple((p // cube_size).astype(int))
        if tuple_cube_idx not in cubes:
            cubes[tuple_cube_idx] = []
        cubes[tuple_cube_idx].append(idx)

    del_k = -1
    k_del = []
    for k, points in cubes.items():
        if len(points) < min_num or len(points) > max_num:
            label[points] = del_k
            del_k -= 1
            k_del.append(k)
    for k in k_del:
        del cubes[k]

    dim_cube_num = np.ceil(map_size / cube_size).astype(int)
    for tuple_cube_idx, point_idx in cubes.items():
        cube_idx = tuple_cube_idx[0] * dim_cube_num**2 + tuple_cube_idx[1] * dim_cube_num + tuple_cube_idx[2]
        label[point_idx] = cube_idx
        output_points[cube_idx] = np.concatenate([map_xyzs[point_idx, :], attribute[point_idx, :]], axis=-1)

    return label, output_points, meta_data



def generate_dataset(mode, dataset_name='mpeg', cube_size=20, min_num=100, max_num=100000, save_path='./data/mvub'):
    path_txt = os.path.join(save_path, f'{mode}.txt')
    with open(path_txt, 'r') as f:
        pcd_paths = f.readlines()

    data = {}
    idx = 0

    for path in pcd_paths:
        path = path.strip()
        pcd = o3d.io.read_point_cloud(path)
        xyzs = np.array(pcd.points)
        pcd.points = o3d.utility.Vector3dVector(xyzs)
        # estimate the normal
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=12))
        pcd.normalize_normals()
        normals = np.array(pcd.normals)

        mask, points, meta_data = divide_cube(xyzs, attribute=normals, cube_size=cube_size, min_num=min_num, max_num=max_num)
        key = Counter(mask)
        if len(points) == 0:
            continue
        print('----------------')
        print('valid patch number:', len(points))
        k = np.array(list(key.values()))
        if len(points) == 0:
            print(20*'***')
            continue


        data[idx] = {'points': points, 'meta_data': meta_data}
        idx += 1

    with open(os.path.join(save_path, f'{dataset_name}_{mode}_cube_size_{cube_size}.pkl'), 'wb') as f:
        pkl.dump(data, f, protocol=2)


def parse_dataset_args():
    parser = argparse.ArgumentParser(description='mpeg Dataset Arguments')

    # data root
    parser.add_argument('--data_root', required=True, type=str, help='directory of MVUB point clouds')
    # cube size
    parser.add_argument('--cube_size', default=20, type=int, help='cube size')
    # minimum points number in each cube when training
    parser.add_argument('--train_min_num', default=1024, type=int, help='minimum points number in each cube when training')
    # minimum points number in each cube when testing
    parser.add_argument('--test_min_num', default=100, type=int, help='minimum points number in each cube when testing')
    # maximum points number in each cube
    parser.add_argument('--max_num', default=40000, type=int, help='maximum points number in each cube')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_dataset_args()
    os.makedirs('./data/mvub', exist_ok=True)
    generate_path_list(args.data_root, output_dir='./data/mvub')  # 生成路径列表

    # 生成训练、验证、测试集
    generate_dataset('train', 'kitti', cube_size=args.cube_size, min_num=args.train_min_num,
                     max_num=args.max_num, save_path='./data/mvub')
    generate_dataset('val', 'kitti', cube_size=args.cube_size, min_num=args.train_min_num,
                     max_num=args.max_num, save_path='./data/mvub')
    generate_dataset('test', 'kitti', cube_size=args.cube_size, min_num=args.test_min_num,
                     max_num=args.max_num, save_path='./data/mvub')
