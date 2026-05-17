# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2021 ETH Zurich, Nikita Rudin
# SPDX-FileCopyrightText: Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Copyright (c) 2024, AgiBot Inc. All rights reserved.

import torch
from torch import Tensor
import numpy as np
from isaacgym.torch_utils import quat_apply, normalize
from typing import Tuple

# 四元数偏航旋转
# 输入：
# - quat ：完整四元数 [x, y, z, w] ，包含roll、pitch、yaw
# - vec ：3D向量 [x, y, z]
# 输出：
# - 将向量 vec 按照 quat 的**偏航角（yaw）**旋转后的新向量
# 应用：忽略倾斜 （roll和pitch），只考虑 水平旋转 （yaw），判断机器人 朝向 某个方向的速度分量
# @ torch.jit.script
def quat_apply_yaw(quat, vec):
    # 1. 复制四元数
    quat_yaw = quat.clone().view(-1, 4)
    # 2. 将roll和pitch分量置零（只保留yaw）
    quat_yaw[:, :2] = 0.
    # 3. 重新归一化四元数
    quat_yaw = normalize(quat_yaw)
    # 4. 用纯偏航四元数旋转向量
    return quat_apply(quat_yaw, vec)

# 将任意角度归一化到 [-π, π] 范围
# @ torch.jit.script
def wrap_to_pi(angles):
    # 1. 对2π取模
    angles %= 2*np.pi
    # 2. 如果角度>π，减去2π使其回到[-π, π]范围
    angles -= 2*np.pi * (angles > np.pi)
    return angles

# 生成在 [lower, upper] 范围内的随机数，但分布偏向中间值
# 在域随机化（Domain Randomization）中：
# - 我们希望在 极端值 （最小/最大）附近采样较少
# - 在 中间值 附近采样较多
# - 这样训练出的策略更鲁棒
# @ torch.jit.script
def torch_rand_sqrt_float(lower, upper, shape, device):
    # type: (float, float, Tuple[int, int], str) -> Tensor
    # 1. 生成[-1, 1]均匀分布的随机数
    r = 2*torch.rand(*shape, device=device) - 1
    # 2. 应用平方根变换（保持符号）
    r = torch.where(r<0., -torch.sqrt(-r), torch.sqrt(r))
    # 3. 归一化到[0, 1]
    r =  (r + 1.) / 2.
    # 4. 缩放到[lower, upper]
    return (upper - lower) * r + lower