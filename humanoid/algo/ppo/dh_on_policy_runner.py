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

import os
import time
import torch
import wandb
import statistics
from collections import deque
from datetime import datetime
from .dh_ppo import DHPPO  # 实现PPO算法的数学计算和网络更新
from .actor_critic_dh import ActorCriticDH # 神经网络结构
from humanoid.algo.vec_env import VecEnv # 向量化环境接口
from torch.utils.tensorboard import SummaryWriter # TensorBoard日志写入器

# 整个训练流程的 核心控制器
# - 初始化训练 : 创建算法、网络、日志系统
# - 执行训练循环 : 收集数据→学习→保存模型
# - 记录日志 : TensorBoard和WandB
# - 保存/加载模型 : 断点续训
class DHOnPolicyRunner:

    # - env : 训练环境(Isaac Gym)
    # - train_cfg : 训练配置(字典格式)
    # - log_dir : 日志保存路径
    # - device : 训练设备(cpu/cuda)
    def __init__(self, env: VecEnv, train_cfg, log_dir=None, device="cpu"):

        self.cfg = train_cfg["runner"]         # Runner相关配置(如保存间隔)
        self.alg_cfg = train_cfg["algorithm"]  # PPO算法参数(学习率、clip参数等)
        self.policy_cfg = train_cfg["policy"]  # 网络结构参数(隐藏层大小等)
        self.all_cfg = train_cfg
        self.wandb_run_name = (    # 生成WandB运行名称
            datetime.now().strftime("%b%d_%H-%M-%S")
            + "_"
            + train_cfg["runner"]["experiment_name"]
            + "_"
            + train_cfg["runner"]["run_name"]
        )
        self.device = device
        self.env = env
        # 计算Critic观察维度
        # - 如果有特权观察(仿真中的"作弊"信息),Critic用它
        # - 如果启用了地形高度测量,需要额外加上高度数据的维度
        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs
        else:
            num_critic_obs = self.env.num_obs
        if self.env.cfg.terrain.measure_heights:
            num_critic_obs = self.env.cfg.env.c_frame_stack * (self.env.cfg.env.single_num_privileged_obs + self.env.cfg.terrain.num_height)
        
        # 使用eval根据名称动态创建Actor-Critic网络：返回 ActorCriticDH 类
        actor_critic_class = eval(self.cfg["policy_class_name"])  # ActorCritic
        # 传入观察维度、动作维度等参数
        actor_critic: ActorCriticDH = actor_critic_class(
            self.env.num_short_obs, self.env.num_single_obs, num_critic_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)
        
        # 创建DHPPO实例,传入网络和算法参数
        alg_class = eval(self.cfg["algorithm_class_name"])  # 传入DHPPO
        self.alg: DHPPO = alg_class(actor_critic, device=self.device, **self.alg_cfg)
        # 保存训练参数
        # 每次迭代每个环境执行多少步(默认24步)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        # 每多少轮保存一次模型(默认100轮)
        self.save_interval = self.cfg["save_interval"]

        # init storage and model
        # 为PPO分配内存，包括观察、动作、奖励、doness等数据
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [self.env.num_obs],
            [num_critic_obs],
            [self.env.num_actions],
        )

        # 初始化日志变量
        # - writer : TensorBoard写入器(延迟初始化)
        # - tot_timesteps : 总步数
        # - tot_time : 总耗时
        # - current_learning_iteration : 当前迭代次数(用于断点续训)
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.it = 0

        # 初始化环境状态
        _, _ = self.env.reset()


    # 训练主循环(核心!)
    # - num_learning_iterations : 训练总迭代次数
    # - init_at_random_ep_len : 是否随机初始化episode长度(增加多样性)
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # 创建TensorBoard写入器,每10秒刷新一次
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        # 随机初始化episode长度：让不同环境从不同的episode长度开始,避免同步
        if init_at_random_ep_len: # False
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        # 获取初始观察
        # Actor的观察 普通观察，X1为47维
        obs = self.env.get_observations()  # BaseTask的get_observations
        # Critic的观察(特权信息,如真实速度、摩擦系数)，如果没有特权观察,Critic也用普通观察，X1是有特权观察的，维度为73
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        
        # 调用的是 PyTorch 框架的内置方法，切换到训练模式，启用dropout等训练特有的行为
        self.alg.actor_critic.train()  # switch to train mode (for dropout for example)

        # 初始化记录变量
        # - ep_infos : episode信息(用于日志)
        # - rewbuffer : 最近100轮的奖励(双端队列)
        # - lenbuffer : 最近100轮的长度
        # - cur_reward_sum : 当前episode的累计奖励(每个环境)
        # - cur_episode_length : 当前episode的长度
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )
        cur_episode_length = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )

        # 计算总迭代次数 + 20000
        tot_iter = self.current_learning_iteration + num_learning_iterations

        # 外层循环(迭代) 共20000轮
        for it in range(self.current_learning_iteration, tot_iter):
            self.it = it
            start = time.time()

            # 计算观察的均值和标准差(用于分析)
            obs_std, obs_mean = torch.std_mean(obs, dim=0)
            # Rollout 收集数据
            # torch.inference_mode() : 不计算梯度,加速推理
            with torch.inference_mode():
                # 初始化
                # ↓
                # ┌─────────────────────────────────────────┐
                # │ 迭代 1 ~ 20000                          │
                # │                                         │
                # │  1. Rollout阶段(收集数据)                │
                # │     - 执行24步,不计算梯度                │
                # │     - 记录观察、动作、奖励               │
                # │                                         │
                # │  2. 学习阶段(更新网络)                   │
                # │     - 计算GAE                           │
                # │     - PPO更新(多轮mini-batch)            │
                # │     - 记录损失                          │
                # │                                         │
                # │  3. 日志和保存                          │
                # │     - TensorBoard记录                   │
                # │     - 每100轮保存模型                   │
                # └─────────────────────────────────────────┘
                # ↓
                # 保存最终模型

                # 1、Rollout阶段(收集数据)
                for i in range(self.num_steps_per_env): # num_steps_per_env = 24
                    # 用当前策略选择动作
                    actions = self.alg.act(obs, critic_obs)
                    # 执行环境步进，根据x1_dh_stand_config.py:167-170定义，dt = 0.001 即物理仿真步长 = 0.001秒 (1000Hz)
                    # legged_robot.py:1354定义：
                    # self.dt = self.cfg.control.decimation * self.sim_params.dt
                            # = 10 * 0.001
                            # = 0.01 秒  (10毫秒)
                    # 即step = 仿真时间前进 0.01 秒 ，策略网络的运行频率是 100Hz
                    # 环境返回:
                    # - obs : 新的观察
                    # - privileged_obs : 特权观察
                    # - rewards : 奖励
                    # - dones : 是否结束
                    # - infos : 额外信息
                    obs, privileged_obs, rewards, dones, infos = self.env.step(actions)
                    # 将数据移到训练设备(如GPU)上
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs, critic_obs, rewards, dones = (
                        obs.to(self.device),
                        critic_obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                    )
                    
                    # 处理环境步进,存储数据到RolloutStorage,处理done信号
                    self.alg.process_env_step(rewards, dones, infos)

                    # 记录episode信息
                    if self.log_dir is not None:
                        # Book keeping
                        # 如果有episode信息,添加到列表
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        # 累加奖励和长度
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        # 找到结束的环境( dones > 0 )
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(
                            cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist()
                        )
                        # 将完成的episode的奖励/长度记录到buffer
                        lenbuffer.extend(
                            cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()
                        )
                        # 重置已完成环境的计数器
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                # 计算收集时间
                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                # 2、计算GAE(广义优势估计)
                # 计算GAE(广义优势估计)和返回值,为PPO更新做准备
                self.alg.compute_returns(critic_obs)

            # 3、更新网络，得到各种损失(PPO核心)
            mean_value_loss, mean_surrogate_loss, mean_state_estimator_loss = self.alg.update()
            
            # 记录日志和保存
            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, "model_{}.pt".format(it)))
            ep_infos.clear()

        # 训练完成后保存最终模型
        self.current_learning_iteration += num_learning_iterations
        self.save(
            os.path.join(
                self.log_dir, "model_{}.pt".format(self.current_learning_iteration)
            )
        )

    # 日志记录方法
    def log(self, locs, width=80, pad=35):
        # 更新统计
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # 记录episode信息到TensorBoard
        ep_string = f""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar("Episode/" + key, value, locs["it"])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        # 计算FPS
        mean_std = self.alg.actor_critic.std.mean()
        fps = int(
            self.num_steps_per_env
            * self.env.num_envs
            / (locs["collection_time"] + locs["learn_time"])
        )
        # 记录各种指标到TensorBoard
        self.writer.add_scalar(
            "Loss/value_function", locs["mean_value_loss"], locs["it"]
        )
        self.writer.add_scalar(
            "Loss/surrogate", locs["mean_surrogate_loss"], locs["it"]
        )
        self.writer.add_scalar(
            "Loss/state_estimator", locs["mean_state_estimator_loss"], locs["it"]
        )
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar(
            "Perf/collection time", locs["collection_time"], locs["it"]
        )
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar(
                "Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"]
            )
            self.writer.add_scalar(
                "Train/mean_episode_length",
                statistics.mean(locs["lenbuffer"]),
                locs["it"],
            )
            self.writer.add_scalar(
                "Train/mean_reward/time",
                statistics.mean(locs["rewbuffer"]),
                self.tot_time,
            )
            self.writer.add_scalar(
                "Train/mean_episode_length/time",
                statistics.mean(locs["lenbuffer"]),
                self.tot_time,
            )

        # 记录观察统计
        for i in range(47):
            self.writer.add_scalar('Observation/obs_mean_'+str(i), locs['obs_mean'][i], locs['it'])
            self.writer.add_scalar('Observation/obs_std_'+str(i), locs['obs_std'][i], locs['it'])

        # 打印日志到控制台
        logstr = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "
        # 格式化输出训练进度,G1 GO2也是这么玩的
        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{logstr.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                f"""{'State estimator loss:':>{pad}} {locs['mean_state_estimator_loss']:.4f}\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
            )
            #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
            #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{logstr.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
            #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
            f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n"""
        )
        print(log_string)

    # 保存模型
    def save(self, path, infos=None):
        torch.save(
            {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "es_optimizer_state_dict": self.alg.state_estimator_optimizer.state_dict(),
                "iter": self.it, # 迭代次数 : 继续训练用
                "infos": infos,
            },
            path,
        )

    # 加载模型
    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path)
        self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            self.alg.state_estimator_optimizer.load_state_dict(loaded_dict["es_optimizer_state_dict"])
        self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    # 获取推理策略，返回推理函数(用于 play.py 测试)。
    def get_inference_policy(self, device=None):
        # 切换训练模式为评估模式
        self.alg.actor_critic.eval()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference

    # 获取推理Critic，返回价值函数(调试用,部署时不需要)
    def get_inference_critic(self, device=None):
        self.alg.actor_critic.eval()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.evaluate
