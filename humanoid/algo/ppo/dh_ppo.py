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
import torch.optim as optim

from .actor_critic_dh import ActorCriticDH
from .rollout_storage import RolloutStorage  # 收集、存储和管理训练数据

# 实现 PPO-Clip算法 的数学计算,包括损失函数、梯度更新等
class DHPPO:
    actor_critic: ActorCriticDH
    def __init__(self,
                 actor_critic,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 lin_vel_idx = 45,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 ):

        self.device = device # 计算设备（CPU 或 GPU）

        self.desired_kl = desired_kl  # 目标 KL 散度 （默认 0.01），用于自适应调整学习率。如果策略更新前后差异太大（KL > 0.01），就降低学习率；反之则提高
        self.schedule = schedule  # 学习率调度策略 ， "fixed" 表示固定学习率不变，也可以设为 "adaptive" 根据 KL 散度动态调整
        self.learning_rate = learning_rate

        # PPO components
        self.actor_critic: ActorCriticDH = actor_critic  # 保存传入的神经网络模型（包含 Actor、Critic、State Estimator、Long History CNN）
        self.actor_critic.to(self.device)
        self.storage = None  # 经验回放缓冲区 ，初始为空，后续通过 init_storage() 初始化，用于存储训练数据
        # 两个优化器 : 一个更新主网络,一个专门更新State Estimator
        # 主优化器 ，更新整个网络（Actor + Critic + Long History），使用 Adam 算法
        self.optimizer = optim.Adam(self.actor_critic.parameters(), 
                                    lr=learning_rate)
        # 独立优化器 ，专门更新 State Estimator 子网络，因为它有单独的 MSE 损失
        self.state_estimator_optimizer = optim.Adam(self.actor_critic.state_estimator.parameters(), 
                                        lr=learning_rate)
        # 单次转移对象 ，用于暂存一步交互数据（观测、动作、奖励等），然后存入 storage
        self.transition = RolloutStorage.Transition() 

        # PPO 核心超参数
        # PPO 裁剪参数 （默认 0.2），限制策略更新幅度。如果新策略与旧策略的比率超出 [1-0.2, 1+0.2] ，就裁剪掉，防止策略突变
        self.clip_param = clip_param 
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches  # 类似深度学习中的 batch size
        self.value_loss_coef = value_loss_coef  # 价值损失系数 （默认 1.0），Critic 网络的损失在总损失中的权重
        self.entropy_coef = entropy_coef  # 熵系数 （默认 0.0），鼓励探索的权重。熵越大策略越随机，设为 0 表示不鼓励探索
        self.gamma = gamma # 折扣因子 （默认 0.998），决定未来奖励的重要性。越接近 1，机器人越"有远见"
        self.lam = lam # GAE 的 λ 参数 （默认 0.95），广义优势估计的平滑系数，平衡偏差和方差
        self.max_grad_norm = max_grad_norm # 梯度裁剪阈值 （默认 1.0），限制梯度的最大范数，防止梯度爆炸
        self.use_clipped_value_loss = use_clipped_value_loss # 是否使用裁剪的价值损失 （默认 True），PPO-Clip 的标准做法，限制 Critic 更新幅度
        self.num_short_obs = self.actor_critic.num_short_obs  # 短期观测维度，从 actor_critic 中获取，用于后续计算
        self.lin_vel_idx = lin_vel_idx # 线速度在特权观测中的索引位置 （默认 45），用于从观测中提取真实线速度，计算 State Estimator 的 MSE 损失

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, None, self.device)

    def test_mode(self):
        self.actor_critic.test()
    
    def train_mode(self):
        self.actor_critic.train()

    # 收集数据时的动作选择
    # - 用当前策略选择动作
    # - 计算价值函数(用于后续GAE)
    # - 记录动作概率(用于PPO更新)
    def act(self, obs, critic_obs):
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions
    
    # 处理环境反馈  存储数据
    def process_env_step(self, rewards, dones, infos):
        # 1. 记录奖励和done
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        # 2. 超时bootstrap(如果是因为时间到结束,加上未来价值估计)
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        # Record the transition
        # 3. 将数据添加到RolloutStorage
        self.storage.add_transitions(self.transition)

        # 4. 清空transition,准备下一步
        self.transition.clear()
        self.actor_critic.reset(dones)
    
    def compute_returns(self, last_critic_obs):
        last_values= self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    # PPO核心更新函数
    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_state_estimator_loss = 0

        # 从storage中提取一个小批次数据，生成mini-batch迭代器
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch in generator:

                # 前向传播，用当前网络重新计算
                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                state_estimator_input = obs_batch[:,-self.num_short_obs:]
                # State Estimator估计的速度
                est_lin_vel = self.actor_critic.state_estimator(state_estimator_input)
                # 从特权信息提取真实速度
                ref_lin_vel = critic_obs_batch[:,self.lin_vel_idx:self.lin_vel_idx+3].clone()
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                # Critic的价值评估
                value_batch = self.actor_critic.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL 自适应学习率
                # KL散度控制 :
                # - 如果新旧策略差异太大 → 降低学习率
                # - 如果差异太小 → 提高学习率
                # - 这个项目配置中 schedule="fixed" ,所以 这个功能没启用
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)

                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        
                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate

                # Surrogate loss PPO核心创新
                # PPO-Clip算法 :
                # - ratio = π_new / π_old : 新旧策略的概率比
                # - 如果ratio在[0.8, 1.2]内 → 正常更新
                # - 如果ratio超出范围 → clip,防止更新过大
                # - 这就是PPO比传统Policy Gradient稳定的原因!

                # 如果某个动作带来了高奖励(advantage > 0):
                # - 增加选择这个动作的概率
                # - 但最多增加到1.2倍(防止过拟合)
                # 如果某个动作带来了低奖励(advantage < 0):
                # - 减少选择这个动作的概率
                # - 但最多减少到0.8倍
                # 新旧策略概率比
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                # 未clip的损失
                surrogate = -torch.squeeze(advantages_batch) * ratio
                # clip后的损失(防止更新过大)
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                         1.0 + self.clip_param)
                # 取两者较大值(保守更新)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                # Critic网络的学习目标 : 准确预测未来回报
                # - 也用clip防止更新过大
                # - MSE损失: (预测值 - 真实回报)²
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                # update all actor_critic.parameters()
                # 总损失 = 四项损失的整合 :
                # 1. surrogate_loss : Actor学习(主要)
                # 2. value_loss : Critic学习(权重1.0)
                # 3. entropy : 鼓励探索(权重0.0,没启用)
                # 4. MSE损失 : State Estimator学习估计速度
                loss = (surrogate_loss + 
                        self.value_loss_coef * value_loss - 
                        self.entropy_coef * entropy_batch.mean() +
                        torch.nn.MSELoss()(est_lin_vel, ref_lin_vel))
                
                # Gradient step 梯度更新
                # 清零梯度
                self.optimizer.zero_grad()
                # 反向传播
                loss.backward()
                # 梯度裁剪
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                # 更新权重
                self.optimizer.step()

                state_estimator_loss = torch.nn.MSELoss()(est_lin_vel, ref_lin_vel)

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_state_estimator_loss += state_estimator_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_state_estimator_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_state_estimator_loss
