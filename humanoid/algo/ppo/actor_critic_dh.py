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
import torch.nn as nn
from torch.distributions import Normal  # 正态分布(用于PPO的随机策略)

# 这里一起创建了4个独立的网络,但训练时分为3个部分使用
# 包括Actor-Critic网络、Long History CNN、State Estimator
# 这种设计的巧妙之处:
# 1. Critic用特权信息训练 ,但最终不需要
# 2. State Estimator 弥补了仿真和现实的传感器差异
# 3. Long History 捕捉时间依赖,让机器人"记住"运动模式
class ActorCriticDH(nn.Module):
    # - num_short_obs : 短期观察帧数(如5帧×12维=60维)
    # - num_proprio_obs : 本体观察维度
    # - num_critic_obs : Critic观察维度(包含特权信息)
    # - num_actions : 动作维度(12个关节)
    # - actor_hidden_dims : Actor网络隐藏层大小
    # - critic_hidden_dims : Critic网络隐藏层大小
    # - state_estimator_hidden_dims : 状态估计器隐藏层
    # - in_channels : CNN输入通道数
    # - kernel_size/filter_size/stride_size : CNN卷积参数
    # - lh_output_dim : Long History输出维度(64)
    def __init__(self,  num_short_obs,
                        num_proprio_obs,
                        num_critic_obs,
                        num_actions,
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        state_estimator_hidden_dims=[256, 128, 64],
                        in_channels = 66,
                        kernel_size=[6, 4],
                        filter_size=[32, 16],
                        stride_size=[3, 2],
                        lh_output_dim=64,
                        init_noise_std=1.0,
                        activation = nn.ELU(),
                        **kwargs):
        if kwargs:
            print("ActorCriticDH.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super(ActorCriticDH, self).__init__()

        
        # define actor net and critic net
        # self.num_short_obs = int(cfg.env.num_single_obs * cfg.env.short_frame_stack), 5 history
        # lh_output_dim is cnn output
        # 3 is state estimator output
        # Actor输入 = 短期历史 + 压缩长历史(64) + 状态估计(3) = 127维
        mlp_input_dim_a = num_short_obs + lh_output_dim + 3
        # num_privileged_obs = int(c_frame_stack * single_num_privileged_obs), 3 history
        # Critic输入 = 特权观察 (训练时用,包含地形高度、摩擦系数等"作弊"信息)
        mlp_input_dim_c = num_critic_obs

        # Policy
        # Actor(决策网络)：根据机器人观察输出动作(关节角度/力矩指令)，Critic只在 训练时 使用
        # 输入(127维)
        # ↓
        # Linear(512) → ELU
        # ↓
        # Linear(256) → ELU
        # ↓
        # Linear(128) → ELU
        # ↓
        # Linear(12)  ← 输出12个关节的动作
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        # actor_hidden_dims = [512, 256, 128]  # 真实调用时，不是默认的[256,256,256]
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                # num_actions policy output(12)
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        # Value function
        # Critic网络：评估当前状态"有多好",用于训练时计算优势函数(Advantage)
        # 输入(特权观察,可能几百维)
        # ↓
        # Linear(768) → ELU
        # ↓
        # Linear(256) → ELU
        # ↓
        # Linear(128) → ELU
        # ↓
        # Linear(1)   ← 输出状态价值V(s)
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        # PPO的随机策略：输出不是确定性动作,而是一个 正态分布
        # - 输出不是确定性动作,而是一个 正态分布
        # - mean = Actor输出
        # - std = 可学习的标准差(初始为1.0)
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False
        
        # define long_history CNN
        # Long History CNN(长历史编码器)
        # - 处理 长时间序列 的机器人观察数据
        # - 用CNN提取时间模式(如运动趋势、周期性)：CNN擅长捕捉局部时间模式，比RNN/LSTM计算更快,适合实时控制
        # - 将长序列压缩为64维特征向量
        # 输入(66通道 × 66维观察)
        # ↓
        # Conv1d(32滤波器, kernel=6, stride=3) → ReLU
        # ↓
        # Conv1d(16滤波器, kernel=4, stride=2) → ReLU
        # ↓
        # Flatten
        # ↓
        # Linear(128) → ELU
        # ↓
        # Linear(64)  ← 压缩后的长历史特征
        long_history_layers = []
        self.in_channels = in_channels
        cnn_output_dim = num_proprio_obs
        for out_channels, kernel_size, stride_size in zip(filter_size, kernel_size, stride_size):
            long_history_layers.append(nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride_size))
            long_history_layers.append(nn.ReLU())
            cnn_output_dim = (cnn_output_dim - kernel_size + stride_size) // stride_size
            in_channels = out_channels
        cnn_output_dim *= out_channels
        long_history_layers.append(nn.Flatten())
        long_history_layers.append(nn.Linear(cnn_output_dim, 128))
        long_history_layers.append(nn.ELU())
        long_history_layers.append(nn.Linear(128, lh_output_dim))
        self.long_history = nn.Sequential(*long_history_layers)
        print(f"long_history CNN: {self.long_history}")
        
        # define state_estimator MLP
        # self.num_short_obs = int(cfg.env.num_single_obs * cfg.env.short_frame_stack), 5 history
        # State Estimator(状态估计器)
        # - 从短期历史 估计机器人的线速度
        # - 输出3维: vx, vy, vz
        # - 因为真实机器人可能 没有速度传感器 ,需要从位置历史推断速度
        # 为什么需要估计速度?
        # - 仿真环境可以直接获取速度(特权信息)
        # - 真实机器人只有IMU(加速度计+陀螺仪)和关节编码器
        # - 通过历史位置变化可以估算速度
        # 输入(60维短期历史)
        # ↓
        # Linear(256) → ELU
        # ↓
        # Linear(128) → ELU
        # ↓
        # Linear(64) → ELU
        # ↓
        # Linear(3)   ← 估计的线速度(x,y,z)
        self.num_short_obs = num_short_obs
        state_estimator_input_dim = num_short_obs
        state_estimator_output_dim = 3
        state_estimator_layers = []
        state_estimator_layers.append(nn.Linear(state_estimator_input_dim, state_estimator_hidden_dims[0]))
        state_estimator_layers.append(activation)
        for l in range(len(state_estimator_hidden_dims)):
            if l == len(state_estimator_hidden_dims) - 1:
                state_estimator_layers.append(nn.Linear(state_estimator_hidden_dims[l], state_estimator_output_dim))
            else:
                state_estimator_layers.append(nn.Linear(state_estimator_hidden_dims[l], state_estimator_hidden_dims[l + 1]))
                state_estimator_layers.append(activation)
        self.state_estimator = nn.Sequential(*state_estimator_layers)
        print(f"state_estimator MLP: {self.state_estimator}")
        
        self.num_proprio_obs = num_proprio_obs

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean*0. + self.std)

    # 训练时
    # 三个网络如何协同工作? 
    # - state_estimator根据short_history短期历史(60维)得出估计速度(3维)
    # - long_history处理长时间序列观察(128维)得出压缩特征(64维)
    # - Actor网络根据前面拼接的观察输出动作12维关节指令
    def act(self, observations, **kwargs):
        short_history = observations[...,-self.num_short_obs:]
        es_vel = self.state_estimator(short_history)
        # 压缩长历史
        compressed_long_history = self.long_history(observations.view(-1, self.in_channels, self.num_proprio_obs))
        # 拼接 60 + 3 + 64 = 127维
        actor_obs = torch.cat((short_history, es_vel, compressed_long_history),dim=-1)
        # Actor网络推理
        self.update_distribution(actor_obs)
        # 输出动作12维关节指令（随机采样）
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    # 推理时
    # 三个网络如何协同工作? 跟训练时的流程几乎相同
    # 但 返回确定性动作 (均值),而不是随机采样
    def act_inference(self, observations):
        short_history = observations[...,-self.num_short_obs:]
        es_vel = self.state_estimator(short_history)
        compressed_long_history = self.long_history(observations.view(-1, self.in_channels, self.num_proprio_obs))
        actor_obs = torch.cat((short_history, es_vel, compressed_long_history),dim=-1)
        actions_mean = self.actor(actor_obs)
        return actions_mean # 返回确定性动作 (均值)

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value