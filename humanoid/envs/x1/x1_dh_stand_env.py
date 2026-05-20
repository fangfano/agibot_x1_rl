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

# 导入基础配置类
from humanoid.envs.base.legged_robot_config import LeggedRobotCfg

# 导入 Isaac Gym 相关的 PyTorch 工具和核心库
from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi

# 导入数学工具函数（将角度限制在 -pi 到 pi 之间）
from humanoid.utils.math import wrap_to_pi

import torch
# 导入腿式机器人基类
from humanoid.envs import LeggedRobot

# 导入地形生成工具
from humanoid.utils.terrain import Terrain

# 自定义张量符号拷贝函数：将 b 的符号赋予 a 的绝对值
def copysign_new(a, b):
    a = torch.tensor(a, device=b.device, dtype=torch.float)
    a = a.expand_as(b)
    return torch.abs(a) * torch.sign(b)

# 将四元数转换为欧拉角 (Roll, Pitch, Yaw)
def get_euler_rpy(q):
    qx, qy, qz, qw = 0, 1, 2, 3
    # 计算 roll (绕 x 轴旋转)
    sinr_cosp = 2.0 * (q[..., qw] * q[..., qx] + q[..., qy] * q[..., qz])
    cosr_cosp = q[..., qw] * q[..., qw] - q[..., qx] * \
        q[..., qx] - q[..., qy] * q[..., qy] + q[..., qz] * q[..., qz]
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    # 计算 pitch (绕 y 轴旋转)，包含防万向节死锁的限制
    sinp = 2.0 * (q[..., qw] * q[..., qy] - q[..., qz] * q[..., qx])
    pitch = torch.where(torch.abs(sinp) >= 1, copysign_new(
        np.pi / 2.0, sinp), torch.asin(sinp))

    # 计算 yaw (绕 z 轴旋转)
    siny_cosp = 2.0 * (q[..., qw] * q[..., qz] + q[..., qx] * q[..., qy])
    cosy_cosp = q[..., qw] * q[..., qw] + q[..., qx] * \
        q[..., qx] - q[..., qy] * q[..., qy] - q[..., qz] * q[..., qz]
    yaw = torch.atan2(siny_cosp, cosy_cosp)

    # 返回限制在 0~2pi 范围内的欧拉角（后续函数会将其转到 -pi~pi）
    return roll % (2*np.pi), pitch % (2*np.pi), yaw % (2*np.pi)

# 获取格式化后的欧拉角张量，限制在 [-pi, pi] 范围内
def get_euler_xyz_tensor(quat):
    r, p, w = get_euler_rpy(quat)
    # 在最后一个维度堆叠 r, p, w
    euler_xyz = torch.stack((r, p, w), dim=-1)
    # 将大于 pi 的角度减去 2pi，映射到 [-pi, pi]
    euler_xyz[euler_xyz > np.pi] -= 2 * np.pi
    return euler_xyz

# 继承自 LeggedRobot，针对 X1 双足/类人机器人做了特殊处理的环境类
class X1DHStandEnv(LeggedRobot):
    '''
    X1DHStandEnv is a class that represents a custom environment for a legged robot.

    Args:
        cfg (LeggedRobotCfg): Configuration object for the legged robot.
        sim_params: Parameters for the simulation.
        physics_engine: Physics engine used in the simulation.
        sim_device: Device used for the simulation.
        headless: Flag indicating whether the simulation should be run in headless mode.

    Attributes:
        last_feet_z (float): The z-coordinate of the last feet position.
        feet_height (torch.Tensor): Tensor representing the height of the feet.
        sim (gymtorch.GymSim): The simulation object.
        terrain (Terrain): The terrain object.
        up_axis_idx (int): The index representing the up axis.
        command_input (torch.Tensor): Tensor representing the command input.
        privileged_obs_buf (torch.Tensor): Tensor representing the privileged observations buffer.
        obs_buf (torch.Tensor): Tensor representing the observations buffer.
        obs_history (collections.deque): Deque containing the history of observations.
        critic_history (collections.deque): Deque containing the history of critic observations.

    Methods:
        _push_robots(): Randomly pushes the robots by setting a randomized base velocity.
        _get_phase(): Calculates the phase of the gait cycle.
        _get_stance_mask(): Calculates the gait phase.
        compute_ref_state(): Computes the reference state.
        create_sim(): Creates the simulation, terrain, and environments.
        _get_noise_scale_vec(cfg): Sets a vector used to scale the noise added to the observations.
        step(actions): Performs a simulation step with the given actions.
        compute_observations(): Computes the observations.
        reset_idx(env_ids): Resets the environment for the specified environment IDs.
    '''
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        # 初始化父类
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        # 初始化记录上一步脚部 Z 轴高度的变量，默认值为脚踝到地面的距离
        self.last_feet_z = self.cfg.rewards.feet_to_ankle_distance
        # 初始化记录脚部抬高高度的张量 (用于计算抬脚间隙奖励)
        self.feet_height = torch.zeros((self.num_envs, 2), device=self.device)
        # 初始化参考关节角度张量 (用于模仿参考步态或提供基准)
        self.ref_dof_pos = torch.zeros((self.num_envs, self.num_actions), device=self.device)      

    def _push_robots(self):
        """ 随机推击机器人。通过给躯干设定随机的线速度和角速度来模拟外部脉冲力。 """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        max_push_angular = self.cfg.domain_rand.max_push_ang_vel
        
        # 生成 XY 平面上的随机速度作为推力
        self.rand_push_force[:, :2] = torch_rand_float(
            -max_vel, max_vel, (self.num_envs, 2), device=self.device)  
        # 将生成的线速度赋予根节点状态张量
        self.root_states[:, 7:9] = self.rand_push_force[:, :2]

        # 生成 XYZ 三个轴上的随机角速度作为扭转推力
        self.rand_push_torque = torch_rand_float(
            -max_push_angular, max_push_angular, (self.num_envs, 3), device=self.device)  
        # 将生成的角速度赋予根节点状态张量
        self.root_states[:, 10:13] = self.rand_push_torque
        
        # 将修改后的状态写回 Isaac Gym 物理引擎
        self.gym.set_actor_root_state_tensor(
            self.sim, gymtorch.unwrap_tensor(self.root_states))

    def  _get_phase(self):
        """ 计算当前步态周期的相位 (Phase)，范围通常在 0 到 1 之间 """
        # 获取一个完整步态周期的时间 (如 0.7 秒)
        cycle_time = self.cfg.rewards.cycle_time
        
        # 判断是否应该进入站立模式（开启了站立切换且速度指令极小）
        if self.cfg.commands.sw_switch:
            # 找出指令速度小于站立阈值的环境
            stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
            # 对于需要站立的环境，将其相位长度计数器清零
            self.phase_length_buf[stand_command] = 0 
            # 计算当前相位：(当前相位于周期内的占比 + 初始相位偏移) * (是否不需要站立)
            # 这使得站立时的相位强制为 0
            phase = (self.phase_length_buf * self.dt / cycle_time + self.gait_start) * (~stand_command)
        else:
            # 如果不使用站立切换逻辑，则正常计算随时间单调递增的相位
            phase = self.episode_length_buf * self.dt / cycle_time + self.gait_start

        return phase

    def _get_stance_mask(self):
        """ 计算支撑相掩码 (Stance Mask)，1 表示支撑(触地)，0 表示摆动(腾空) """
        phase = self._get_phase()
        # 利用正弦函数将相位划分为两半，正半轴和负半轴对应两条腿的交替
        sin_pos = torch.sin(2 * torch.pi * phase)
        
        stance_mask = torch.zeros((self.num_envs, 2), device=self.device)
        # 左脚支撑相：sin 值为正时
        stance_mask[:, 0] = sin_pos >= 0
        # 右脚支撑相：sin 值为负时
        stance_mask[:, 1] = sin_pos < 0
        
        # 添加双足支撑相：当相位处于切换点附近 (sin值接近0) 时，双脚同时支撑
        stance_mask[torch.abs(sin_pos) < 0.1] = 1

        return stance_mask

    def generate_gait_time(self,envs):
        """ 为选定的环境随机生成各个步态（如行走、站立、旋转）的持续时间 """
        if len(envs) == 0:
            return

        random_tensor_list = []
        # 遍历配置中的所有步态类型
        for i in range(len(self.cfg.commands.gait)):
            name = self.cfg.commands.gait[i]
            # 获取该步态允许的时间比例范围
            gait_time_range = self.cfg.commands.gait_time_range[name]
            # 在范围内随机采样
            random_tensor_single = torch_rand_float(gait_time_range[0],
                                            gait_time_range[1],
                                            (len(envs), 1),device=self.device)
            random_tensor_list.append(random_tensor_single)

        # 拼接所有步态的随机采样值
        random_tensor = torch.cat([random_tensor_list[i] for i in range(len(self.cfg.commands.gait))], dim=1)
        # 求和以计算各项的比例
        current_sum = torch.sum(random_tensor,dim=1,keepdim=True)
        # 将比例映射到整个 episode 的最大步数上
        scaled_tensor = random_tensor * (self.max_episode_length / current_sum)
        # 将其错位平移，使第 0 列为 0，便于后续累加
        scaled_tensor[:,1:] = scaled_tensor[:,:-1].clone()
        scaled_tensor[:,0] *= 0.0
        
        # 累加得到各个步态的切换时间点 (Tick)
        # 例如: [0, 200, 500]，代表 0~200 步为步态 1，200~500 步为步态 2
        self.gait_time[envs] = torch.cumsum(scaled_tensor,dim=1).int()
     
    def _resample_commands(self):
        """ 检查是否到达当前步态的切换时间点，如果到达，则重新采样对应的运动指令 """
        """ Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        for i in range(len(self.cfg.commands.gait)):
            # 找出当前步数刚好等于某一步态切换时间点的环境 ID
            env_ids = (self.episode_length_buf == self.gait_time[:,i]).nonzero(as_tuple=False).flatten()
            if len(env_ids) > 0:
                # 动态获取当前应切换的步态对应的重新采样函数名称
                name = '_resample_' + self.cfg.commands.gait[i] + '_command'
                # 通过反射获取该函数对象
                resample_command = getattr(self, name)
                # 执行对应的重采样函数
                resample_command(env_ids)

    def _resample_stand_command(self, env_ids):
        """ 采样站立指令：所有目标速度归零 """
        self.commands[env_ids, 0] = torch.zeros(len(env_ids), device=self.device)
        self.commands[env_ids, 1] = torch.zeros(len(env_ids), device=self.device)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch.zeros(len(env_ids), device=self.device)
        else:
            self.commands[env_ids, 2] = torch.zeros(len(env_ids), device=self.device)
            
    def _resample_walk_sagittal_command(self, env_ids):
        """ 采样矢状面(前后)行走指令：X轴有速度，Y轴和旋转归零 """
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch.zeros(len(env_ids), device=self.device)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch.zeros(len(env_ids), device=self.device)
        else:
            self.commands[env_ids, 2] = torch.zeros(len(env_ids), device=self.device)

    def _resample_walk_lateral_command(self, env_ids):
        """ 采样额状面(左右横移)行走指令：Y轴有速度，X轴和旋转归零 """
        self.commands[env_ids, 0] = torch.zeros(len(env_ids), device=self.device)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch.zeros(len(env_ids), device=self.device)
        else:
            self.commands[env_ids, 2] = torch.zeros(len(env_ids), device=self.device)
    
    def _resample_rotate_command(self, env_ids):
        """ 采样原地旋转指令：X轴和Y轴归零，仅有旋转角速度或朝向角 """
        self.commands[env_ids, 0] = torch.zeros(len(env_ids), device=self.device)
        self.commands[env_ids, 1] = torch.zeros(len(env_ids), device=self.device)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)

    def _resample_walk_omnidirectional_command(self,env_ids):
        """ 采样全向行走指令：X轴、Y轴、旋转全都有随机目标值 """
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        
    def _post_physics_step_callback(self):
        """ 在计算观测和奖励之前调用的回调函数。更新相位、重采样指令、处理推击扰动等。 """
        # 相位计数器 +1
        self.phase_length_buf += 1
        # 尝试重采样指令（内部会判断是否到达切换点）
        self._resample_commands()
        
        # 如果启用了绝对朝向模式，将朝向误差转化为角速度指令
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)

        # 如果启用了地形高度测量，更新高度数据
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()

        # 根据配置的间隔和课程进度，触发随机推击干扰
        if self.cfg.domain_rand.push_robots:
            i = int(self.common_step_counter/self.cfg.domain_rand.update_step)
            if i >= len(self.cfg.domain_rand.push_duration):
                i = len(self.cfg.domain_rand.push_duration) - 1
            duration = self.cfg.domain_rand.push_duration[i]/self.dt
            if self.common_step_counter % self.cfg.domain_rand.push_interval <= duration:
                self._push_robots()
            else:
                # 停止推击
                self.rand_push_force.zero_()
                self.rand_push_torque.zero_()

    def compute_ref_state(self):
        """ 计算参考关节状态（即基于相位的开环运动学步态基准，网络可以在此基础上输出微调动作） """
        phase = self._get_phase()
        sin_pos = torch.sin(2 * torch.pi * phase)
        sin_pos_l = sin_pos.clone()
        sin_pos_r = sin_pos.clone()

        self.ref_dof_pos = torch.zeros_like(self.dof_pos)
        
        # 左腿摆动期处理
        sin_pos_l[sin_pos_l > 0] = 0 # 支撑期置零
        # 摆动期按 sin 曲线施加各个关节的角度偏置 (模拟抬腿动作)
        self.ref_dof_pos[:, 0] = -sin_pos_l * self.cfg.rewards.final_swing_joint_delta_pos[0]
        self.ref_dof_pos[:, 1] = -sin_pos_l * self.cfg.rewards.final_swing_joint_delta_pos[1]
        self.ref_dof_pos[:, 2] = -sin_pos_l * self.cfg.rewards.final_swing_joint_delta_pos[2]
        self.ref_dof_pos[:, 3] = -sin_pos_l * self.cfg.rewards.final_swing_joint_delta_pos[3]
        self.ref_dof_pos[:, 4] = -sin_pos_l * self.cfg.rewards.final_swing_joint_delta_pos[4]
        self.ref_dof_pos[:, 5] = -sin_pos_l * self.cfg.rewards.final_swing_joint_delta_pos[5]
        
        # 右腿摆动期处理
        sin_pos_r[sin_pos_r < 0] = 0 # 支撑期置零
        self.ref_dof_pos[:, 6] = sin_pos_r * self.cfg.rewards.final_swing_joint_delta_pos[6]
        self.ref_dof_pos[:, 7] = sin_pos_r * self.cfg.rewards.final_swing_joint_delta_pos[7]
        self.ref_dof_pos[:, 8] = sin_pos_r * self.cfg.rewards.final_swing_joint_delta_pos[8]
        self.ref_dof_pos[:, 9] = sin_pos_r * self.cfg.rewards.final_swing_joint_delta_pos[9]
        self.ref_dof_pos[:, 10] = sin_pos_r * self.cfg.rewards.final_swing_joint_delta_pos[10]
        self.ref_dof_pos[:, 11] = sin_pos_r * self.cfg.rewards.final_swing_joint_delta_pos[11]

        # 双脚支撑期置零
        self.ref_dof_pos[torch.abs(sin_pos) < 0.1] = 0.
        
        # 将参考动作设定为参考角度的两倍 (适配后续控制缩放)
        self.ref_action = 2 * self.ref_dof_pos
        
        # 最终的参考关节位置 = 增量摆动角度 + 默认站立角度
        self.ref_dof_pos += self.default_dof_pos


    def create_sim(self):
        """ 创建物理仿真环境实例及地形 """
        self.up_axis_idx = 2  # Z轴向上
        self.sim = self.gym.create_sim(
            self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)

        if mesh_type == 'plane':
            self._create_ground_plane()
        elif mesh_type == 'heightfield':
            self._create_heightfield()
        elif mesh_type == 'trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError(
                "Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()


    def _get_noise_scale_vec(self, cfg):
        """ 设置用于给观测数据添加均匀分布噪声的缩放向量 """
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros(
            self.cfg.env.num_single_obs, device=self.device)
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        # 运动指令无噪声
        noise_vec[0: self.cfg.env.num_commands] = 0.  
        # 关节位置噪声
        noise_vec[self.cfg.env.num_commands: self.cfg.env.num_commands+self.num_actions] = noise_scales.dof_pos * self.obs_scales.dof_pos
        # 关节速度噪声
        noise_vec[self.cfg.env.num_commands+self.num_actions: self.cfg.env.num_commands+2*self.num_actions] = noise_scales.dof_vel * self.obs_scales.dof_vel
        # 上一次动作无噪声
        noise_vec[self.cfg.env.num_commands+2*self.num_actions: self.cfg.env.num_commands+3*self.num_actions] = 0.  
        # 机身角速度噪声
        noise_vec[self.cfg.env.num_commands+3*self.num_actions: self.cfg.env.num_commands+3*self.num_actions + 3] = noise_scales.ang_vel * self.obs_scales.ang_vel   
        # 机身欧拉角姿态噪声
        noise_vec[self.cfg.env.num_commands+3*self.num_actions + 3: self.cfg.env.num_commands+3*self.num_actions + 6] = noise_scales.quat * self.obs_scales.quat         
        return noise_vec

    def step(self, actions):
        """ 执行一步仿真。如果开启了参考动作（残差控制），则将策略网络的输出叠加在参考动作上。 """
        if self.cfg.env.use_ref_actions:
            actions += self.ref_action
        return super().step(actions)

    # 计算观测向量 (X1机器人定制版)
    def compute_observations(self):
        """ 构建给 Actor（策略网络）和 Critic（价值评估网络）的观测输入 """
        # 1. 获取当前相位及开环步态基准
        phase = self._get_phase()
        self.compute_ref_state()

        # 将相位转换为循环特征，供神经网络理解周期性
        sin_pos = torch.sin(2 * torch.pi * phase).unsqueeze(1)
        cos_pos = torch.cos(2 * torch.pi * phase).unsqueeze(1)
        
        # 2. 获取支撑相掩码和实际足端触地掩码
        stance_mask = self._get_stance_mask()  
        contact_mask = self.contact_forces[:, self.feet_indices, 2] > 5.
        
        # 3. 拼接命令输入部分 (正余弦相位 + 3维目标速度)
        self.command_input = torch.cat(
            (sin_pos, cos_pos, self.commands[:, :3] * self.commands_scale), dim=1)
        
        # 记录关节真实位置与参考开环位置的偏差
        diff = self.dof_pos - self.ref_dof_pos
        
        # 4. 构建 Critic 特权观察（包含未受噪声污染的物理真值，维度 73）
        privileged_obs_buf = torch.cat((
            self.command_input,                                                    # 2+3=5: 指令与相位
            (self.dof_pos - self.default_joint_pd_target) * self.obs_scales.dof_pos, # 12: 关节位置差
            self.dof_vel * self.obs_scales.dof_vel,                                # 12: 关节速度
            self.actions,                                                          # 12: 历史动作
            diff,                                                                  # 12: 参考角度误差
            self.base_lin_vel * self.obs_scales.lin_vel,                           # 3: 机体真实线速度
            self.base_ang_vel * self.obs_scales.ang_vel,                           # 3: 机体角速度
            self.base_euler_xyz * self.obs_scales.quat,                            # 3: 机体姿态
            self.rand_push_force[:, :2],                                           # 2: 施加的干扰力
            self.rand_push_torque,                                                 # 3: 施加的干扰力矩
            self.env_frictions,                                                    # 1: 地面摩擦系数真值
            self.body_mass / 10.,                                                  # 1: 机身配重真值
            stance_mask,                                                           # 2: 目标支撑相
            contact_mask,                                                          # 2: 真实支撑相
        ), dim=-1)
        
        # 5. 构建 Actor 观察 (基于传感器的实际读数，引入域随机化延迟模拟)
        # 根据配置获取含有随机延迟的关节位置和速度
        if self.cfg.domain_rand.add_dof_lag:
            # ... (延迟更新逻辑) ...
            if self.cfg.domain_rand.randomize_dof_lag_timesteps_perstep:
                self.dof_lag_timestep = torch.randint(self.cfg.domain_rand.dof_lag_timesteps_range[0], 
                                                  self.cfg.domain_rand.dof_lag_timesteps_range[1]+1,(self.num_envs,),device=self.device)
                cond = self.dof_lag_timestep > self.last_dof_lag_timestep + 1
                self.dof_lag_timestep[cond] = self.last_dof_lag_timestep[cond] + 1
                self.last_dof_lag_timestep = self.dof_lag_timestep.clone()
            self.lagged_dof_pos = self.dof_lag_buffer[torch.arange(self.num_envs), :self.num_actions, self.dof_lag_timestep.long()]
            self.lagged_dof_vel = self.dof_lag_buffer[torch.arange(self.num_envs), -self.num_actions:, self.dof_lag_timestep.long()]  
        elif self.cfg.domain_rand.add_dof_pos_vel_lag: # 关节位置和速度具有不同延迟时
            # ... (延迟更新逻辑) ...
            if self.cfg.domain_rand.randomize_dof_pos_lag_timesteps_perstep:
                self.dof_pos_lag_timestep = torch.randint(self.cfg.domain_rand.dof_pos_lag_timesteps_range[0], 
                                                  self.cfg.domain_rand.dof_pos_lag_timesteps_range[1]+1,(self.num_envs,),device=self.device)
                cond = self.dof_pos_lag_timestep > self.last_dof_pos_lag_timestep + 1
                self.dof_pos_lag_timestep[cond] = self.last_dof_pos_lag_timestep[cond] + 1
                self.last_dof_pos_lag_timestep = self.dof_pos_lag_timestep.clone()
            self.lagged_dof_pos = self.dof_pos_lag_buffer[torch.arange(self.num_envs), :, self.dof_pos_lag_timestep.long()]
                
            if self.cfg.domain_rand.randomize_dof_vel_lag_timesteps_perstep:
                self.dof_vel_lag_timestep = torch.randint(self.cfg.domain_rand.dof_vel_lag_timesteps_range[0], 
                                                  self.cfg.domain_rand.dof_vel_lag_timesteps_range[1]+1,(self.num_envs,),device=self.device)
                cond = self.dof_vel_lag_timestep > self.last_dof_vel_lag_timestep + 1
                self.dof_vel_lag_timestep[cond] = self.last_dof_vel_lag_timestep[cond] + 1
                self.last_dof_vel_lag_timestep = self.dof_vel_lag_timestep.clone()
            self.lagged_dof_vel = self.dof_vel_lag_buffer[torch.arange(self.num_envs), :, self.dof_vel_lag_timestep.long()]
        else: # 无延迟
            self.lagged_dof_pos = self.dof_pos
            self.lagged_dof_vel = self.dof_vel

        # 获取含有随机延迟的 IMU 数据 (姿态角和角速度)
        if self.cfg.domain_rand.add_imu_lag:    
            # ... (IMU 延迟更新逻辑) ...
            if self.cfg.domain_rand.randomize_imu_lag_timesteps_perstep:
                self.imu_lag_timestep = torch.randint(self.cfg.domain_rand.imu_lag_timesteps_range[0], 
                                                  self.cfg.domain_rand.imu_lag_timesteps_range[1]+1,(self.num_envs,),device=self.device)
                cond = self.imu_lag_timestep > self.last_imu_lag_timestep + 1
                self.imu_lag_timestep[cond] = self.last_imu_lag_timestep[cond] + 1
                self.last_imu_lag_timestep = self.imu_lag_timestep.clone()
            self.lagged_imu = self.imu_lag_buffer[torch.arange(self.num_envs), :, self.imu_lag_timestep.int()]
            self.lagged_base_ang_vel = self.lagged_imu[:,:3].clone()
            self.lagged_base_euler_xyz = self.lagged_imu[:,-3:].clone()
        else: # 无延迟         
            self.lagged_base_ang_vel = self.base_ang_vel[:,:3]
            self.lagged_base_euler_xyz = self.base_euler_xyz[:,-3:]
        
        # 将延迟后的关节位置映射为距基准位置的差值
        q = (self.lagged_dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos
        dq = self.lagged_dof_vel * self.obs_scales.dof_vel  

        # 拼接单步 Actor 观察向量 (基础维度 47)
        obs_buf = torch.cat((
            self.command_input,                                # 5: 指令+相位
            q,                                                 # 12: 延迟关节角度
            dq,                                                # 12: 延迟关节速度
            self.actions,                                      # 12: 上一步动作
            self.lagged_base_ang_vel * self.obs_scales.ang_vel, # 3: 延迟机身角速度
            self.lagged_base_euler_xyz * self.obs_scales.quat,  # 3: 延迟机身姿态角
        ), dim=-1)

        # 扩充附加观测（如是否静止指令）
        if self.cfg.env.num_single_obs == 48:
            stand_command = (torch.norm(self.commands[:, :3], dim=1, keepdim=True) <= self.cfg.commands.stand_com_threshold)
            obs_buf = torch.cat((obs_buf, stand_command),dim=1)
            
        # 扩充高度场测量进入特权观测
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements
            privileged_obs_buf = torch.cat((privileged_obs_buf.clone(), heights), dim=-1)
        
        # 给最终观测施加人工噪声模拟真实传感器误差
        if self.add_noise:  
            obs_now = obs_buf.clone() + (2 * torch.rand_like(obs_buf) -1) * self.noise_scale_vec * self.cfg.noise.noise_level
        else:
            obs_now = obs_buf.clone()

        # 存入历史滑动队列
        self.obs_history.append(obs_now)
        self.critic_history.append(privileged_obs_buf)

        # 拼接历史帧，形成网络最终的 1D 张量输入
        obs_buf_all = torch.stack([self.obs_history[i]
                                   for i in range(self.obs_history.maxlen)], dim=1)  # 形状为 N, T, K
        self.obs_buf = obs_buf_all.reshape(self.num_envs, -1)  # 展平为 N, T*K
        
        # 拼接 Critic 历史帧
        self.privileged_obs_buf = torch.cat([self.critic_history[i] for i in range(self.cfg.env.c_frame_stack)], dim=1)

    def reset_idx(self, env_ids):
        """ 重置指定的若干环境的状态和内部缓存器 """
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return
        # 课程学习更新（如适用）
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
            self.update_command_curriculum(env_ids)
        
        # 物理状态重置
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        
        # 随机属性重新分配
        self.randomize_dof_props(env_ids)
        self._refresh_actor_dof_props(env_ids)
        self.randomize_lag_props(env_ids)
        
        # 清零历史与状态缓存
        self.last_last_actions[env_ids] = 0.
        self.actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.last_rigid_state[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.last_root_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.phase_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        
        # 随机设定每个环境重新启动时的相位起始偏移量（0或0.5半周期）
        self.gait_start[env_ids] = torch.randint(0, 2, (len(env_ids),)).to(self.device)*0.5
        
        # 重新生成步态与目标命令
        self.generate_gait_time(env_ids)
        self._resample_commands()
        
        # 记录 log
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        if self.cfg.terrain.mesh_type == "trimesh":
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
            
        # 修复重置后的物理引擎状态同步问题
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        
        # 重新读取重置后的姿态真值
        self.base_quat[env_ids] = self.root_states[env_ids, 3:7]
        self.base_euler_xyz = get_euler_xyz_tensor(self.base_quat)
        self.projected_gravity[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.gravity_vec[env_ids])
        self.base_lin_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 7:10])
        self.base_ang_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 10:13])
        self.feet_quat = self.rigid_state[:, self.feet_indices, 3:7]
        self.feet_euler_xyz = get_euler_xyz_tensor(self.feet_quat)
        
        # 清空死掉环境的历史帧观测数据（防止新开局带入死前状态）
        for i in range(self.obs_history.maxlen):
            self.obs_history[i][env_ids] *= 0
        for i in range(self.critic_history.maxlen):
            self.critic_history[i][env_ids] *= 0
        
    def _init_buffers(self):
        """ 初始化该环境专属的张量缓冲器 (如步态时间追踪和相位追踪) """
        super()._init_buffers()
        # 记录每一个环境的各个步态持续周期
        self.gait_time = torch.zeros(self.num_envs, len(self.cfg.commands.gait) ,dtype=torch.int, device=self.device, requires_grad=False)
        # 记录相位的当前计数步
        self.phase_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long)
        # 记录相位偏移
        self.gait_start = torch.randint(0, 2, (self.num_envs,)).to(self.device)*0.5

# ================================================ Rewards (各类奖励函数实现) ================================================== #
    def _reward_ref_joint_pos(self):
        """ 鼓励实际关节位置逼近根据相位生成的参考关节位置 """
        joint_pos = self.dof_pos.clone()
        pos_target = self.ref_dof_pos.clone()
        # 对于站立指令，目标回归到默认站立状态
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        pos_target[stand_command] = self.default_dof_pos.clone()
        diff = joint_pos - pos_target
        # 使用指数函数提供连续的平滑奖励
        r = torch.exp(-2 * torch.norm(diff, dim=1)) - 0.2 * torch.norm(diff, dim=1).clamp(0, 0.5)
        r[stand_command] = 1.0 # 站立状态下如果完美站立给满分
        return r
    
    def _reward_feet_distance(self):
        """ 惩罚双脚距离过近(会绊倒)或过远(劈叉) """
        foot_pos = self.rigid_state[:, self.feet_indices, :2]
        foot_dist = torch.norm(foot_pos[:, 0, :] - foot_pos[:, 1, :], dim=1)
        fd = self.cfg.rewards.foot_min_dist
        max_df = self.cfg.rewards.foot_max_dist
        # 超出安全距离区间才受惩罚
        d_min = torch.clamp(foot_dist - fd, -0.5, 0.)
        d_max = torch.clamp(foot_dist - max_df, 0, 0.5)
        return (torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)) / 2

    def _reward_knee_distance(self):
        """ 惩罚双膝盖距离过近或过远 (仿生约束) """
        foot_pos = self.rigid_state[:, self.knee_indices, :2]
        foot_dist = torch.norm(foot_pos[:, 0, :] - foot_pos[:, 1, :], dim=1)
        fd = self.cfg.rewards.foot_min_dist
        max_df = self.cfg.rewards.foot_max_dist / 2 # 膝盖最大距离比脚稍小
        d_min = torch.clamp(foot_dist - fd, -0.5, 0.)
        d_max = torch.clamp(foot_dist - max_df, 0, 0.5)
        return (torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)) / 2

    def _reward_foot_slip(self):
        """ 惩罚脚底在地面滑动。仅当足底存在接触力且仍有线速度时触发惩罚。 """
        contact = self.contact_forces[:, self.feet_indices, 2] > 5. # 提取有效触地布尔值
        foot_speed_norm = torch.norm(self.rigid_state[:, self.feet_indices, 10:12], dim=2) # XY面上的足端速度
        rew = torch.sqrt(foot_speed_norm)
        rew *= contact # 只在触地时惩罚速度
        return torch.sum(rew, dim=1)

    def _reward_feet_air_time(self):
        """ 奖励足端拥有足够长的腾空时间，鼓励走出完整的迈步动作，而不是碎步蹭地 """
        contact = self.contact_forces[:, self.feet_indices, 2] > 5.
        stance_mask = self._get_stance_mask().clone()
        # 速度慢时将其全部视为支撑相，跳过腾空时间的计算
        stance_mask[torch.norm(self.commands[:, :3], dim=1) < 0.05] = 1 
        
        # 检测是否是从腾空刚刚变为触地的瞬间 (First Contact)
        self.contact_filt = torch.logical_or(torch.logical_or(contact, stance_mask), self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * self.contact_filt
        
        # 累计腾空时间
        self.feet_air_time += self.dt
        # 给予奖励并限制最高上限
        air_time = self.feet_air_time.clamp(0, 0.5) * first_contact
        # 一旦触地，把计时器清零
        self.feet_air_time *= ~self.contact_filt
        return air_time.sum(dim=1)

    def _reward_feet_contact_number(self):
        """ 奖励实际脚底接触情况符合步态支撑相(Stance Mask)设定的情况 """
        contact = self.contact_forces[:, self.feet_indices, 2] > 5.
        stance_mask = self._get_stance_mask().clone()
        # 站立指令时强制要求双脚着地掩码
        stance_mask[torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold] = 1
        # 匹配则奖励 1，不匹配(比如该落地没落地)则扣 0.3
        reward = torch.where(contact == stance_mask, 1, -0.3)
        return torch.mean(reward, dim=1)

    def _reward_orientation(self):
        """ 鼓励机器人躯干保持平整的姿态，惩罚过大的 Roll(横滚) 和 Pitch(俯仰) 角度 """
        quat_mismatch = torch.exp(-torch.sum(torch.abs(self.base_euler_xyz[:, :2]), dim=1) * 10)
        # 通过投影重力向量的 XY 分量二次约束平整度
        orientation = torch.exp(-torch.norm(self.projected_gravity[:, :2], dim=1) * 20)
        return (quat_mismatch + orientation) / 2.

    def _reward_feet_contact_forces(self):
        """ 惩罚双脚落地瞬间受到过高的硬着陆冲击力，以保护机械结构 """
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) - self.cfg.rewards.max_contact_force).clip(0, 400), dim=1)

    def _reward_default_joint_pos(self):
        """ 鼓励大部分不应过大偏移的关节回到默认安全待机位。特别放宽了 Pitch(俯仰) 因为需要走路，重罚 Yaw 和 Roll 偏移 """
        joint_diff = self.dof_pos - self.default_joint_pd_target
        left_yaw_roll = joint_diff[:, [1,2,5]]
        right_yaw_roll = joint_diff[:, [7,8,11]]
        yaw_roll = torch.norm(left_yaw_roll, dim=1) + torch.norm(right_yaw_roll, dim=1)
        # 允许0.1范围内的死区，超过重罚
        yaw_roll = torch.clamp(yaw_roll - 0.1, 0, 50)
        return torch.exp(-yaw_roll * 100) - 0.01 * torch.norm(joint_diff, dim=1)

    def _reward_base_height(self):
        """ 鼓励机身保持在预设的目标高度。以接触地面的脚的平均 Z 坐标为参照进行计算。 """
        stance_mask = self._get_stance_mask()
        # 计算所有着地脚的平均 Z 轴坐标
        measured_heights = torch.sum(
            self.rigid_state[:, self.feet_indices, 2] * stance_mask, dim=1) / torch.sum(stance_mask, dim=1)
        # 基座绝对高度减去脚部参考基准
        base_height = self.root_states[:, 2] - (measured_heights - self.cfg.rewards.feet_to_ankle_distance)
        return torch.exp(-torch.abs(base_height - self.cfg.rewards.base_height_target) * 100)

    def _reward_base_acc(self):
        """ 惩罚躯干过大的线加速度，鼓励平稳运行，防震 """
        root_acc = self.last_root_vel - self.root_states[:, 7:13]
        rew = torch.exp(-torch.norm(root_acc, dim=1) * 3)
        return rew

    def _reward_vel_mismatch_exp(self):
        """ 惩罚不应当产生运动的方向(比如直走时产生的 Z 轴弹跳速度和侧向滚动速度) """
        lin_mismatch = torch.exp(-torch.square(self.base_lin_vel[:, 2]) * 10) # 惩罚Z轴上跳下窜
        ang_mismatch = torch.exp(-torch.norm(self.base_ang_vel[:, :2], dim=1) * 5.) # 惩罚Roll和Pitch的角速度

        c_update = (lin_mismatch + ang_mismatch) / 2.
        return c_update

    def _reward_track_vel_hard(self):
        """ 强制对齐追踪奖励：同时严格考察线速度(XY轴)和角速度(Yaw)，偏差过大会扣分 """
        # 线速度误差
        lin_vel_error = torch.norm(
            self.commands[:, :2] - self.base_lin_vel[:, :2], dim=1)
        lin_vel_error_exp = torch.exp(-lin_vel_error * 10)

        # 角速度误差
        ang_vel_error = torch.abs(
            self.commands[:, 2] - self.base_ang_vel[:, 2])
        ang_vel_error_exp = torch.exp(-ang_vel_error * 10)

        # 线性扣分与指数奖励结合
        linear_error = 0.2 * (lin_vel_error + ang_vel_error)
        r = (lin_vel_error_exp + ang_vel_error_exp) / 2. - linear_error
        return r
    
    def _reward_tracking_lin_vel(self):
        """ 线速度精确追踪奖励 """
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        # 平方误差用于运动时，绝对误差用于站立静止时
        lin_vel_error_square = torch.sum(torch.square(
            self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        lin_vel_error_abs = torch.sum(torch.abs(
            self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        r_square = torch.exp(-lin_vel_error_square * self.cfg.rewards.tracking_sigma)
        r_abs = torch.exp(-lin_vel_error_abs * self.cfg.rewards.tracking_sigma * 2)
        r = torch.where(stand_command, r_abs, r_square)
        return r

    def _reward_tracking_ang_vel(self):
        """ 角速度(Yaw)精确追踪奖励 """   
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        ang_vel_error_square = torch.square(
            self.commands[:, 2] - self.base_ang_vel[:, 2])
        ang_vel_error_abs = torch.abs(
            self.commands[:, 2] - self.base_ang_vel[:, 2])
        r_square = torch.exp(-ang_vel_error_square * self.cfg.rewards.tracking_sigma)
        r_abs = torch.exp(-ang_vel_error_abs * self.cfg.rewards.tracking_sigma * 2)
        r = torch.where(stand_command, r_abs, r_square)
        return r 
    
    def _reward_feet_clearance(self):
        """ 鼓励摆动腿抬高获得足够的安全离地间隙（防绊倒） """
        contact = self.contact_forces[:, self.feet_indices, 2] > 5.

        # 计算当前步相较于上一步的 Z 轴增量，累积到 self.feet_height
        feet_z = self.rigid_state[:, self.feet_indices, 2] - self.cfg.rewards.feet_to_ankle_distance
        delta_z = feet_z - self.last_feet_z
        self.feet_height += delta_z
        self.last_feet_z = feet_z

        swing_mask = 1 - self._get_stance_mask()

        # 摆动期最高点的高度应当在 target_feet_height 和 target_feet_height_max 之间
        rew_pos = (self.feet_height > self.cfg.rewards.target_feet_height) * (self.feet_height < self.cfg.rewards.target_feet_height_max)
        rew_pos = torch.sum(rew_pos * swing_mask, dim=1)
        # 脚踩地后间隙记录器归零
        self.feet_height *= ~contact
        return rew_pos

    def _reward_low_speed(self):
        """ 约束小速度场景：防止指令给的是慢走，结果机器人走得过快或反向移动 """
        absolute_speed = torch.abs(self.base_lin_vel[:, 0])
        absolute_command = torch.abs(self.commands[:, 0])

        # 定义速度区间
        speed_too_low = absolute_speed < 0.5 * absolute_command
        speed_too_high = absolute_speed > 1.2 * absolute_command
        speed_desired = ~(speed_too_low | speed_too_high)

        # 检查正反向是否匹配
        sign_mismatch = torch.sign(
            self.base_lin_vel[:, 0]) != torch.sign(self.commands[:, 0])

        reward = torch.zeros_like(self.base_lin_vel[:, 0])

        # 根据匹配情况赋分，错方向最重罚，过快不给分，区间内给满分
        reward[speed_too_low] = -1.0
        reward[speed_too_high] = 0.
        reward[speed_desired] = 1.2
        reward[sign_mismatch] = -2.0
        
        # 仅在非站立指令下生效
        return reward * (self.commands[:, 0].abs() > 0.05)
    
    def _reward_torques(self):
        """ 绝对惩罚：全局电机力矩的总消耗平方（鼓励节能） """
        return torch.sum(torch.square(self.torques), dim=1)
    
    def _reward_ankle_torques(self):
        """ 单独针对踝关节电机的扭矩惩罚，双足脚踝特别容易发力过猛导致发热和抖动 """
        ankle_idx = [4,5,10,11]
        return torch.sum(torch.square(self.torques[:,ankle_idx]), dim=1)
    
    def _reward_feet_rotation(self):
        """ 惩罚双脚不需要的空中翻转姿态 (主要是 Roll 和 Pitch 角度) """
        feet_euler_xyz = self.feet_euler_xyz
        rotation = torch.sum(torch.square(feet_euler_xyz[:,:,:2]),dim=[1,2])
        r = torch.exp(-rotation*15)
        return r

    def _reward_dof_vel(self):
        """ 惩罚过大的关节速度，鼓励舒缓受控的运动 """
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_acc(self):
        """ 惩罚过大的关节加速度（保护减速器，减少高频抖动） """
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)
    
    def _reward_collision(self):
        """ 强力惩罚除了脚底之外的部位碰撞（如膝盖或者屁股磕到台阶） """
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_action_smoothness(self):
        """ 行动平滑度惩罚：约束连续两次网络输出的 Action 变化率不要过大（防止动作剧烈抽搐） """
        # 第一项惩罚一阶差分
        term_1 = torch.sum(torch.square(
            self.last_actions - self.actions), dim=1)
        # 第二项惩罚二阶差分
        term_2 = torch.sum(torch.square(
            self.actions + self.last_last_actions - 2 * self.last_actions), dim=1)
        # 第三项是对 Action 绝对值的正则化
        term_3 = 0.05 * torch.sum(torch.abs(self.actions), dim=1)
        return term_1 + term_2 + term_3
    
    def _reward_termination(self):
        """ 摔倒的终止惩罚。只有因摔倒死亡才惩罚，如果是因为达到了时间上限 Timeout 则不罚。 """
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_stand_still(self):
        """ 站立静止奖励：在下达站立指令时，鼓励关节乖乖停在默认角度 """
        stand_command = (torch.norm(self.commands[:, :3], dim=1) <= self.cfg.commands.stand_com_threshold)
        r = torch.exp(-torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1))
        # 仅当处于站立命令模式下才赋予该奖励
        r = torch.where(stand_command, r.clone(),
                        torch.zeros_like(r))
        return r
    
    def _reward_feet_stumble(self):
        """ 惩罚脚部横向被绊住的情况（如果脚的侧向撞击力大于垂直承受力的5倍，即为绊倒） """
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)

    def _reward_dof_pos_limits(self):
        """ 软限位惩罚：当关节角度逼近最大/最小物理极限时给予扣分，防止硬怼极限造成损坏 """
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # 下限越界量
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.) # 上限越界量
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        """ 软限速惩罚：同理，防止关节转速逼近电机最大极速 """
        # 限制单关节惩罚最大值为 1 rad/s，避免过大的个别项带崩整体奖励数值
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_dof_torque_limits(self):
        """ 软限力惩罚：防止输出扭矩逼近电机的峰值电流阈值 """
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)
