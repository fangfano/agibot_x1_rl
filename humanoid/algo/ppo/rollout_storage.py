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

# 收集、存储和管理训练数据
# 这个文件实现了 经验回放缓冲区 ,专门用于On-Policy算法(PPO)
# 与环境交互产生的数据 会存储到RolloutStorage中，并在DHPPO中批量提取处理
class RolloutStorage:
    class Transition:
        def __init__(self):
            # 存储单步交互的所有数据
            self.observations = None # 观察
            self.critic_observations = None # Critic观察
            self.actions = None # 动作
            self.rewards = None # 奖励
            self.dones = None # 终止标志
            self.values = None # 价值函数输出
            self.actions_log_prob = None # 动作对数概率
            self.action_mean = None # 动作均值
            self.action_sigma = None # 动作标准差
            self.hidden_states = None # 隐藏状态
            self.next_proprio_obs = None # 下一个环境观察
        
        def clear(self):
            self.__init__()

    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape, num_single_obs=None, device='cpu'):

        self.device = device

        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape

        # Core
        # 预分配固定大小的内存(24步 × 环境数)
        # 所有数据在GPU上(加速计算)
        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)
        if privileged_obs_shape[0] is not None:
            self.privileged_observations = torch.zeros(num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device)
        else:
            self.privileged_observations = None
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # For PPO
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        if num_single_obs is not None:
            self.next_proprio_obs = torch.zeros(num_transitions_per_env, num_envs, num_single_obs, device=self.device)
            
        self.num_single_obs = num_single_obs
        # rnn
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        self.step = 0

    # 每执行一步环境,就把数据写入缓冲区
    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        # 将单步数据写入预分配的GPU张量
        # RolloutStorage (GPU张量):
        # ├── observations:     [24步, 4096环境, 127维]
        # ├── privileged_observations: [24步, 4096环境, 58维]
        # ├── actions:          [24步, 4096环境, 12维]
        # ├── rewards:          [24步, 4096环境, 1维]
        # ├── dones:            [24步, 4096环境, 1维]
        # ├── values:           [24步, 4096环境, 1维]
        # ├── actions_log_prob: [24步, 4096环境, 1维]
        # ├── mu:               [24步, 4096环境, 12维]
        # └── sigma:            [24步, 4096环境, 12维]
        self.observations[self.step].copy_(transition.observations)
        if self.privileged_observations is not None: self.privileged_observations[self.step].copy_(transition.critic_observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        self._save_hidden_states(transition.hidden_states)
        if self.num_single_obs is not None:
            self.next_proprio_obs[self.step].copy_(transition.next_proprio_obs)
        self.step += 1 # 步进计数器

    def _save_hidden_states(self, hidden_states):
        if hidden_states is None or hidden_states==(None, None):
            return
        # make a tuple out of GRU hidden state sto match the LSTM format
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)

        # initialize if needed 
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device) for i in range(len(hid_a))]
            self.saved_hidden_states_c = [torch.zeros(self.observations.shape[0], *hid_c[i].shape, device=self.device) for i in range(len(hid_c))]
        # copy the states
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])


    def clear(self):
        self.step = 0

    # compute_returns ⭐ 核心算法
    # 实现的是GAE(广义优势估计)算法 :
    # - gamma (γ) : 折扣因子(0.998),未来奖励的衰减
    # - lam (λ) : GAE参数(0.95),平衡偏差和方差
    # - 计算每个时间步的 优势 (比预期好多少)
    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        # 从后往前计算(动态规划)
        for step in reversed(range(self.num_transitions_per_env)): # 从 step=23 倒着算到 step=0，因为优势计算依赖"未来"的信息，动态规划需要从终点开始倒推。
            if step == self.num_transitions_per_env - 1: # 最后一步 step==23
                next_values = last_values 
            else:
                next_values = self.values[step + 1]

            # 如果没结束,继续计算
            next_is_not_terminal = 1.0 - self.dones[step].float()
            # TD误差: 实际奖励 + 折扣未来价值 - 当前价值预期
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            # GAE: 当前TD误差 + 折扣的未来优势
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            # 优势 A_t = 实际回报 - 预期回报
            #         = (r_t + γ*r_{t+1} + γ²*r_{t+2} + ...) - V(s_t)
            # 如果 A_t > 0: 这个动作比预期好,应该增加概率
            # 如果 A_t < 0: 这个动作比预期差,应该减少概率
            
            # 回报 = 优势 + 当前价值
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
        # 标准化优势(均值为0,标准差为1)
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def get_statistics(self):
        done = self.dones
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()

    # ⭐ 数据采样
    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        # 随机打乱
        indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        if self.privileged_observations is not None:
            critic_observations = self.privileged_observations.flatten(0, 1)
        else:
            critic_observations = observations

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)
        if self.num_single_obs is not None:
            next_proprio_obs = self.next_proprio_obs.flatten(0, 1)
            rewards = self.rewards.flatten(0, 1)

        # 提取一个小批次的数据
        for epoch in range(num_epochs):
            for i in range(num_mini_batches):

                start = i*mini_batch_size
                end = (i+1)*mini_batch_size
                batch_idx = indices[start:end]

                obs_batch = observations[batch_idx]
                critic_observations_batch = critic_observations[batch_idx]
                actions_batch = actions[batch_idx]
                target_values_batch = values[batch_idx]
                returns_batch = returns[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                advantages_batch = advantages[batch_idx]
                old_mu_batch = old_mu[batch_idx]
                old_sigma_batch = old_sigma[batch_idx]
                if self.num_single_obs is not None:
                    next_proprio_obs_batch = next_proprio_obs[batch_idx]
                    rewards_batch = rewards[batch_idx]
                    yield next_proprio_obs_batch, rewards_batch, obs_batch, critic_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, \
                        old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (None, None), None
                else:
                    yield obs_batch, critic_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, \
                        old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (None, None), None
