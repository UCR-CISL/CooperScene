"""Folder layout of the CooperScene releases, shared by the converters.

v1: <data_root>/<split>/<scene>/<agent>/<frame>.{pcd,yaml}
v2: <data_root>/<scene>/<agent>/<frame>.{pcd,yaml} and <data_root>/splits.json
"""
import json
import os
from os import path as osp
from typing import Callable, List, Optional, Tuple

import numpy as np

_SPLIT_KEYS = {'train': 'train', 'validate': 'val', 'val': 'val',
               'test': 'test'}

# LiDAR axes (x forward, y left, z up) -> camera axes (x right, y down,
# z forward)
CARLA_TO_CV_CAM = np.array([
    [0, 1, 0, 0],
    [0, 0, -1, 0],
    [1, 0, 0, 0],
    [0, 0, 0, 1]
], dtype=np.float64)


def load_splits(data_root: str) -> Optional[dict]:
    """Content of splits.json (v2), or None (v1)."""
    p = osp.join(data_root, 'splits.json')
    if not osp.exists(p):
        return None
    with open(p, 'r') as f:
        return json.load(f)


def data_version(data_root: str) -> str:
    splits = load_splits(data_root)
    if splits is None:
        return '1.0'
    return str(splits.get('data_version', splits.get('version', '2')))


def split_scenes(data_root: str, split: str
                 ) -> Optional[List[Tuple[str, str, Callable[[str], bool]]]]:
    """Scenes of a split as (scene, scene_dir, keep).

    scene_dir is relative to data_root and keep(frame) tells whether a
    frame belongs to the split. Returns None if the split does not exist.
    """
    splits = load_splits(data_root)
    if splits is None:
        split_path = osp.join(data_root, split)
        if not osp.isdir(split_path):
            return None
        return [(d, osp.join(split, d), lambda frame: True)
                for d in sorted(os.listdir(split_path))
                if osp.isdir(osp.join(split_path, d))]

    key = _SPLIT_KEYS.get(split, split)
    if key not in splits:
        return None
    ranges = {}
    for e in splits[key]:
        ranges.setdefault(str(e['scene']), []).append(
            (int(e['first_tick']), int(e['last_tick'])))

    def make_keep(rs):
        def keep(frame: str) -> bool:
            try:
                t = int(frame)
            except ValueError:
                return False
            return any(a <= t <= b for a, b in rs)
        return keep

    return [(scene, scene, make_keep(rs))
            for scene, rs in sorted(ranges.items(), key=lambda x: int(x[0]))
            if osp.isdir(osp.join(data_root, scene))]


def agent_dirs(scene_path: str) -> List[str]:
    """Agent folders of a scene (0 = infrastructure, 1-3 = CAVs)."""
    return sorted(d for d in os.listdir(scene_path)
                  if d.isdigit() and osp.isdir(osp.join(scene_path, d)))


def camera_from_yaml(cam_data: dict):
    """(lidar2cam, cam2img, distortion) from `camera0` of a frame file.

    lidar2cam is returned in the camera convention (z forward).
    """
    extrinsic = np.array(cam_data['extrinsic'], dtype=np.float64)
    if extrinsic[2, 0] < 0.5:
        extrinsic = CARLA_TO_CV_CAM @ extrinsic
    cam2img = np.array(cam_data['intrinsic'], dtype=np.float64)[:3, :3]
    distortion = cam_data.get('distortion')
    if distortion is not None:
        distortion = [float(x) for x in np.array(
            distortion, dtype=np.float64).reshape(-1)]
    return (extrinsic.astype(np.float32).tolist(),
            cam2img.astype(np.float32).tolist(), distortion)
