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

from humanoid import LEGGED_GYM_ROOT_DIR
import os
import copy

from humanoid.envs import *
from humanoid.utils import  get_args, task_registry, Logger
from humanoid.utils.helpers import get_load_path, class_to_dict
from datetime import datetime

import torch
from humanoid.algo.ppo import ActorCriticDH

# 专门用于真机部署的策略包装类 ,把训练时的复杂网络简化为推理时需要的部分
class ExportedDH(torch.nn.Module):
    def __init__(self, actor, long_history, state_estimator, num_short_obs, in_channels, num_proprio_obs):
        super().__init__()
        # 复制训练好的三个网络组件并移到CPU上(实际机器人通常在CPU运行)
        # - actor : 决策网络(根据观察输出动作)
        # - long_history : 长历史编码器(处理长时间序列观察)
        # - state_estimator : 状态估计器(从短期历史估计速度等状态)
        self.actor = copy.deepcopy(actor).cpu()
        self.long_history = copy.deepcopy(long_history).cpu()
        self.state_estimator = copy.deepcopy(state_estimator).cpu()
        self.num_short_obs = num_short_obs
        self.in_channels = in_channels
        self.num_proprio_obs = num_proprio_obs
    
    # 这是机器人实际运行时的推理流程:
    # 1. 提取短期历史 : 从观察中取出最近几帧的数据
    # 2. 状态估计 : 用 state_estimator 从短期历史估计速度(机器人可能没有速度传感器)
    # 3. 压缩长历史 : 用 long_history 将长时间序列压缩为特征向量
    # 4. 拼接特征 : 将短期历史、估计速度、压缩长历史拼接在一起
    # 5. 决策 : actor 网络根据拼接的特征输出动作(关节角度/力矩)
    def forward(self, observations):
        short_history = observations[...,-self.num_short_obs:]
        es_vel = self.state_estimator(short_history)
        compressed_long_history = self.long_history(observations.view(-1, self.in_channels, self.num_proprio_obs))
        actor_obs = torch.cat((short_history, es_vel, compressed_long_history),dim=-1)
        actions_mean = self.actor(actor_obs)
        return actions_mean
    
    # 使用 TorchScript 将模型导出:
    # - torch.jit.script() : 将PyTorch模型转换为独立的、可优化的格式
    # - 转换后的模型 不需要Python环境 就能运行,适合部署到C++或嵌入式系统
    def export(self, path):
        self.to("cpu")
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)  
    
# 主导出流程
def export_policy(args):
    # 从任务注册表获取环境配置和训练配置。
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    
    # 计算网络需要的观察维度:
    # - num_critic_obs : Critic网络的观察数量(训练时用,导出时不需要)
    # - num_short_obs : 短期历史观察帧数
    train_cfg_dict = class_to_dict(train_cfg)
    policy_cfg = train_cfg_dict["policy"]
    num_critic_obs = env_cfg.env.num_privileged_obs
    if env_cfg.terrain.measure_heights:
        num_critic_obs = env_cfg.env.c_frame_stack * (env_cfg.env.single_num_privileged_obs +env_cfg.terrain.num_height)
    num_short_obs = env_cfg.env.short_frame_stack * env_cfg.env.num_single_obs
    
    # 创建Actor-Critic网络  演员-评论家模型，这里应该是PPO
    # 包括Actor网络、Long History CNN、State Estimator
    actor_critic_class = eval(train_cfg_dict["runner"]["policy_class_name"])
    actor_critic: ActorCriticDH = actor_critic_class(
        num_short_obs, env_cfg.env.num_single_obs, num_critic_obs, env_cfg.env.num_actions, **policy_cfg
    )

    # 从日志目录加载训练保存的模型权重文件(通常是 .pt 文件)
    log_root_encoder = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported_data')
    model_path = get_load_path(log_root_encoder, load_run=args.load_run, checkpoint=args.checkpoint)
    print("Load model from:", model_path)
    loaded_dict = torch.load(model_path)
    actor_critic.load_state_dict(loaded_dict["model_state_dict"])
    
    # 只提取推理需要的组件 (不要Critic网络,因为它只在训练时用)
    exported_policy = ExportedDH(actor_critic.actor,
                                 actor_critic.long_history,
                                 actor_critic.state_estimator,
                                 num_short_obs,
                                 policy_cfg["in_channels"],
                                 env_cfg.env.num_single_obs)

    # 创建带时间戳的文件夹,将模型保存为 policy_dh.jit 文件
    current_date_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    root_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', 
                            train_cfg.runner.experiment_name, 'exported_policies',
                            current_date_time)
    os.makedirs(root_path, exist_ok=True)
    dir_name = "policy_dh.jit"
    path = os.path.join(root_path, dir_name)
    exported_policy.export(path)
    print("Export policy to:", path)

# 将训练好的强化学习策略(神经网络模型)导出为可以在实际机器人上部署的格式
# C++部署 : 如果RK3588运行的是C++程序(如ROS2),需要使用LibTorch(C++版本的PyTorch)。
# ONNX格式 : 如果想获得更好的性能和兼容性,可以考虑导出为ONNX格式,然后用RKNN(RK3588的推理引擎)加速。
# 获取命令行参数,调用导出函数。 -1 表示自动选择最新的训练结果
if __name__ == '__main__':
    EXPORT_POLICY = True
    args = get_args()
    if args.load_run == None:
        args.load_run = -1
    if args.checkpoint == None:
        args.checkpoint = -1
    export_policy(args)
    