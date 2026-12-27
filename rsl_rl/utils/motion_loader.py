from __future__ import annotations
import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from tqdm import tqdm

import mjlab.utils.lab_api.math as math_utils

from .symmetry import AXIAL_VECTOR_SIGNS, POLAR_VECTOR_SIGNS, left_right_permutation


class AMPLoader:
    def __init__(self, motion_file: str,
                 body_names: Sequence[str],
                 anchor_name: str,
                 all_body_names: Sequence[str],
                 device: str = "cuda:0",
                 *,
                 mirror_expert: bool = False):
        """Load AMP motion data.

        Args:
            motion_file: Path to a single .npz file or a directory of .npz files.
            body_names: Names of the target bodies to track.
            anchor_name: Name of the anchor (root) body.
            all_body_names: Ordered list of *all* body names in the model.
                Used to index legacy clips without body_names metadata.
            device: Torch device.
            mirror_expert: Include a mirrored copy of each sampled transition.
        """
        assert os.path.exists(motion_file), f"Invalid path: {motion_file}"

        self._num_bodies = len(body_names)
        self._mirror_indices = None
        if mirror_expert:
            body_indices = left_right_permutation(body_names, device)
            indices = []
            signs = []
            offset = 0
            # Reflect R as S @ R @ S, keeping its first two columns flattened
            # row by row. S reflects the lateral axis.
            rotation_signs = (1, -1, -1, 1, 1, -1)
            for feature_signs in (
                POLAR_VECTOR_SIGNS,
                rotation_signs,
                POLAR_VECTOR_SIGNS,
                AXIAL_VECTOR_SIGNS,
            ):
                width = len(feature_signs)
                components = torch.arange(width, device=device)
                indices.append((body_indices[:, None] * width + components).flatten() + offset)
                signs.append(torch.tensor(feature_signs, device=device).repeat(self._num_bodies))
                offset += self._num_bodies * width
            self._mirror_indices = torch.cat(indices)
            self._mirror_signs = torch.cat(signs)

        # 检查是文件还是文件夹
        if os.path.isfile(motion_file):
            # 单个文件的情况（保持向后兼容）
            motion_files = [motion_file]
            motion_names = [os.path.splitext(os.path.basename(motion_file))[0]]
        elif os.path.isdir(motion_file):
            # 文件夹的情况：递归查找所有子目录下的 .npz 文件
            motion_names = []
            motion_files = []
            for root, _dirs, files in os.walk(motion_file):
                for filename in sorted(files):
                    if filename.endswith('.npz'):
                        motion_names.append(os.path.splitext(filename)[0])
                        motion_files.append(os.path.join(root, filename))
            motion_files, motion_names = zip(*sorted(zip(motion_files, motion_names))) if motion_files else ([], [])
            motion_files, motion_names = list(motion_files), list(motion_names)
            assert len(motion_files) > 0, f"No npz files found in directory: {motion_file}"
        else:
            raise ValueError(f"Path is neither a file nor a directory: {motion_file}")
        
        # 存储所有motion的数据列表
        self.motion_names = motion_names
        self._next_motion = 0
        self._body_pos_b_list = []
        self._body_quat_b_list = []
        self._body_ori_b_list = []
        self._body_lin_vel_b_list = []
        self._body_ang_vel_b_list = []
        
        # 处理每个motion文件
        for motion_idx, (motion_name, motion_path) in enumerate(zip(motion_names, motion_files)):
            print(f"Processing motion {motion_idx+1}/{len(motion_files)}: {motion_name}")
            data = np.load(motion_path)
            
            if motion_idx == 0:
                self.fps = data["fps"]

            clip_names = data["body_names"].tolist() if "body_names" in data else list(all_body_names)
            body_pos_w = data["body_pos_w"]
            if len(clip_names) != body_pos_w.shape[1]:
                raise ValueError(f"Body names do not match the body dimension in {motion_path}")
            try:
                body_indexes = [clip_names.index(name) for name in body_names]
                anchor_index = clip_names.index(anchor_name)
            except ValueError as error:
                raise ValueError(f"{motion_path}: {error}") from error
            
            _dof_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
            _dof_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
            _body_pos_w = torch.tensor(body_pos_w, dtype=torch.float32, device=device)
            _body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
            _body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
            _body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)
            
            time_step_total = _dof_pos.shape[0]
            
            # 为当前motion初始化存储
            _body_pos_b = torch.zeros((time_step_total, self._num_bodies, 3), dtype=torch.float32, device=device)
            _body_quat_b = torch.zeros((time_step_total, self._num_bodies, 4), dtype=torch.float32, device=device)
            _body_ori_b = torch.zeros((time_step_total, self._num_bodies, 6), dtype=torch.float32, device=device)
            _body_lin_vel_b = torch.zeros((time_step_total, self._num_bodies, 3), dtype=torch.float32, device=device)
            _body_ang_vel_b = torch.zeros((time_step_total, self._num_bodies, 3), dtype=torch.float32, device=device)
            
            # 处理所有帧
            for frame_idx in tqdm(range(time_step_total), desc=f"Preloading AMP data for {motion_name}"):
                # 获取当前帧的anchor和body数据
                tgt_anchor_pos_w = _body_pos_w[frame_idx, anchor_index, :].squeeze().unsqueeze(0).repeat(self._num_bodies, 1)
                tgt_anchor_quat_w = _body_quat_w[frame_idx, anchor_index, :].squeeze().unsqueeze(0).repeat(self._num_bodies, 1)
                tgt_body_pos_w = _body_pos_w[frame_idx, body_indexes, :]
                tgt_body_quat_w = _body_quat_w[frame_idx, body_indexes, :]
                tgt_body_lin_vel_w = _body_lin_vel_w[frame_idx, body_indexes, :]
                tgt_body_ang_vel_w = _body_ang_vel_w[frame_idx, body_indexes, :]

                # 计算body相对于anchor的位置和姿态 (局部坐标系)
                tgt_robot_body_pos_b, tgt_robot_body_quat_b = (
                    math_utils.subtract_frame_transforms(
                        tgt_anchor_pos_w,
                        tgt_anchor_quat_w,
                        tgt_body_pos_w,
                        tgt_body_quat_w,
                    )
                )

                # 将姿态四元数转换为旋转矩阵的前两列
                mat = math_utils.matrix_from_quat(tgt_robot_body_quat_b)
                tgt_robot_body_ori_b = mat[..., :, :2].reshape(self._num_bodies, 6)

                # 将速度转换到每个body自己的局部坐标系
                tgt_body_lin_vel_b = math_utils.quat_apply_inverse(
                    tgt_body_quat_w,
                    tgt_body_lin_vel_w,
                )

                tgt_body_ang_vel_b = math_utils.quat_apply_inverse(
                    tgt_body_quat_w,
                    tgt_body_ang_vel_w,
                )

                # 存储当前帧的局部坐标系数据
                _body_pos_b[frame_idx] = tgt_robot_body_pos_b
                _body_quat_b[frame_idx] = tgt_robot_body_quat_b
                _body_ori_b[frame_idx] = tgt_robot_body_ori_b
                _body_lin_vel_b[frame_idx] = tgt_body_lin_vel_b
                _body_ang_vel_b[frame_idx] = tgt_body_ang_vel_b
            
            # 将当前motion的数据添加到列表
            self._body_pos_b_list.append(_body_pos_b)
            self._body_quat_b_list.append(_body_quat_b)
            self._body_ori_b_list.append(_body_ori_b)
            self._body_lin_vel_b_list.append(_body_lin_vel_b)
            self._body_ang_vel_b_list.append(_body_ang_vel_b)
        
        # 为了向后兼容，使用第一个motion的数据作为默认值
        self.time_step_total = self._body_pos_b_list[0].shape[0]
        self.motion_total_time = self.time_step_total / self.fps
        self._body_pos_b = self._body_pos_b_list[0]
        self._body_quat_b = self._body_quat_b_list[0]
        self._body_ori_b = self._body_ori_b_list[0]
        self._body_lin_vel_b = self._body_lin_vel_b_list[0]
        self._body_ang_vel_b = self._body_ang_vel_b_list[0]

    @property
    def observation_dim(self) -> int:
        obs_dim = (3 + 6 + 3 + 3) * self._num_bodies  # pos, mat[:,:2], lin_vel, ang_vel
        return obs_dim

    def feed_forward_generator(self, num_mini_batch, mini_batch_size):
        """Sample adjacent frames, appending one mirror per pair when enabled."""
        num_motions = len(self._body_pos_b_list)

        for _ in range(num_mini_batch):
            # Continue across PPO updates, even when there are more clips than batches.
            motion_idx = self._next_motion
            self._next_motion = (motion_idx + 1) % num_motions
            features = (
                self._body_pos_b_list[motion_idx],
                self._body_ori_b_list[motion_idx],
                self._body_lin_vel_b_list[motion_idx],
                self._body_ang_vel_b_list[motion_idx],
            )
            num_frames = features[0].shape[0]
            idxs = torch.randint(0, num_frames, (mini_batch_size,), device=features[0].device)
            pair_idxs = torch.stack((idxs, (idxs + 1).clamp(max=num_frames - 1)))
            pairs = torch.cat(
                [feature[pair_idxs].flatten(start_dim=-2) for feature in features],
                dim=-1,
            )
            if self._mirror_indices is not None:
                mirrored = pairs.index_select(-1, self._mirror_indices) * self._mirror_signs
                pairs = torch.cat((pairs, mirrored), dim=1)
            yield pairs[0], pairs[1]
