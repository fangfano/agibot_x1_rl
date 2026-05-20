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

import sys
from isaacgym import gymapi   # Isaac Gym 的核心 API
from isaacgym import gymutil  # Isaac Gym 工具函数
import numpy as np
import torch

# Base class for RL tasks
# 不同项目的这个类完全相同，宇树H1几乎一摸一样
# 强化学习任务基类，管理仿真环境、缓冲区、观测和渲染等核心功能
# 是 Isaac Gym 强化学习框架的基础组件，为具体的人形机器人环境提供通用的配置和任务管理功能
class BaseTask():
    # 接收配置对象、仿真参数、物理引擎、设备类型和无头模式标志。
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        # 获取 Isaac Gym 的 API 实例
        self.gym = gymapi.acquire_gym()

        self.sim_params = sim_params
        self.physics_engine = physics_engine
        self.sim_device = sim_device
        sim_device_type, self.sim_device_id = gymutil.parse_device_str(
            self.sim_device)
        self.headless = headless  # 是否启动图形界面显示训练结果

        # env device is GPU only if sim is on GPU and use_gpu_pipeline=True, otherwise returned tensors are copied to CPU by physX.
        if sim_device_type == 'cuda' and sim_params.use_gpu_pipeline:
            self.device = self.sim_device
        else:
            self.device = 'cpu'

        # headless模式下不启用图形渲染（-1 表示无图形设备）
        # graphics device for rendering, -1 for no rendering
        self.graphics_device_id = self.sim_device_id
        if self.headless == True:
            self.graphics_device_id = -1

        # 从配置中获取环境数量、观测维度、动作维度等参数
        self.num_envs = cfg.env.num_envs
        self.num_obs = cfg.env.num_observations
        self.num_short_obs = int(cfg.env.num_single_obs * cfg.env.short_frame_stack)
        self.num_privileged_obs = cfg.env.num_privileged_obs
        self.num_actions = cfg.env.num_actions
        self.num_single_obs = cfg.env.num_single_obs

        # optimization flags for pytorch JIT
        # 关闭 PyTorch JIT 的性能分析模式，提高运行速度
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)

        # 创建观测值缓冲区，存储所有环境的观测数据
        # allocate buffers
        self.obs_buf = torch.zeros(
            self.num_envs, self.num_obs, device=self.device, dtype=torch.float)
        # 总奖励缓冲区
        self.rew_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float)
        # new reward buffers for exp rewrads
        # 负奖励缓冲区（用于分析）
        self.neg_reward_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float)
        # 正奖励缓冲区（用于分析）
        self.pos_reward_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float)

        # 标记哪些环境需要重置
        self.reset_buf = torch.ones(
            self.num_envs, device=self.device, dtype=torch.long)
        # 记录每个 episode 的长度
        self.episode_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long)
        # 标记是否超时
        self.time_out_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool)
        # 特权观测用于训练时的额外信息（如地形高度、摩擦力等），推理时不可用
        if self.num_privileged_obs is not None:
            self.privileged_obs_buf = torch.zeros(
                self.num_envs, self.num_privileged_obs, device=self.device, dtype=torch.float)
        else:
            self.privileged_obs_buf = None

        # 存储额外的调试或日志信息
        self.extras = {}

        # create envs, sim and viewer
        # 创建仿真场景（子类实现）
        self.create_sim()   
        self.gym.prepare_sim(self.sim) # 准备仿真器
        self.enable_viewer_sync = True # 启用查看器同步
        self.viewer = None

        # if running with a viewer, set up keyboard shortcuts and camera
        if self.headless == False:
            # subscribe to keyboard shortcuts
            self.viewer = self.gym.create_viewer(      # 创建图形查看器
                self.sim, gymapi.CameraProperties())
            self.gym.subscribe_viewer_keyboard_event(  # 绑定 ESC 键退出
                self.viewer, gymapi.KEY_ESCAPE, "QUIT")
            self.gym.subscribe_viewer_keyboard_event(  # 绑定 V 键切换同步模式
                self.viewer, gymapi.KEY_V, "toggle_viewer_sync")

            # 创建一个 相机传感器（Camera Sensor） ，用于在仿真环境中捕获视觉信息
            # 可能存在下面的用途：
            # - 视觉观测 ：让机器人通过相机获取环境图像作为强化学习的输入
            # - 录制视频 ：记录仿真过程用于可视化或调试
            # - 渲染截图 ：获取仿真场景的图像输出
            camera_properties = gymapi.CameraProperties()
            camera_properties.width = 720
            camera_properties.height = 480
            camera_handle = self.gym.create_camera_sensor(
                self.envs[0], camera_properties)
            self.camera_handle = camera_handle
        else:
            # pass
            camera_properties = gymapi.CameraProperties()
            camera_properties.width = 720
            camera_properties.height = 480
            camera_handle = self.gym.create_camera_sensor(
                self.envs[0], camera_properties)
            self.camera_handle = camera_handle

    # 返回当前观测缓冲区
    def get_observations(self):
        return self.obs_buf

    # 返回特权观测缓冲区
    def get_privileged_observations(self):
        return self.privileged_obs_buf

    # RMA（Robotic Manipulation Architecture）相关的观测
    def get_rma_observations(self):
        return self.rma_obs_buf

    # 重置指定环境，需要子类实现
    def reset_idx(self, env_ids):
        """Reset selected robots"""
        raise NotImplementedError

    # 重置所有环境，并执行一步零动作获取初始观测
    def reset(self):
        """ Reset all robots"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs, privileged_obs, _, _, _ = self.step(torch.zeros(
            self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs, privileged_obs

    # 执行一步仿真，需要子类实现
    def step(self, actions):
        raise NotImplementedError

    # 渲染方法，仅在非无头模式下工作
    def render(self, sync_frame_time=True):
        if self.viewer:
            # 检查用户是否关闭了查看器窗口，如果是则退出程序
            # check for window closed
            if self.gym.query_viewer_has_closed(self.viewer):
                sys.exit()

            # check for keyboard events
            # 处理键盘事件（退出或切换同步模式）
            for evt in self.gym.query_viewer_action_events(self.viewer):
                if evt.action == "QUIT" and evt.value > 0:
                    sys.exit()
                elif evt.action == "toggle_viewer_sync" and evt.value > 0:
                    self.enable_viewer_sync = not self.enable_viewer_sync

            # fetch results
            if self.device != 'cpu':
                self.gym.fetch_results(self.sim, True)

            # step graphics
            # - 如果启用同步：更新图形、绘制查看器、同步帧时间
            # - 否则：仅轮询查看器事件  
            if self.enable_viewer_sync:
                self.gym.step_graphics(self.sim)
                self.gym.draw_viewer(self.viewer, self.sim, True)
                if sync_frame_time:
                    self.gym.sync_frame_time(self.sim)
            else:
                self.gym.poll_viewer_events(self.viewer)
