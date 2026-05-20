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
from typing import Tuple  # Tuple : 类型提示,用于标注函数返回多个值
from datetime import datetime  # datetime 获取当前时间,用于创建日志文件夹

from humanoid.algo import VecEnv  # 向量化环境接口(可以同时运行多个环境实例加速训练)
from humanoid.algo import DHOnPolicyRunner  # 在线策略训练运行器(执行PPO等算法)

from humanoid import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR  # 项目根目录和环境目录的路径常量。
# 导入各种自定义的辅助函数
from .helpers import get_args, update_cfg_from_args, class_to_dict, get_load_path, set_seed, parse_sim_params
# 导入LeggedRobotCfg : 机器人环境配置(物理参数、奖励权重等)
# 导入LeggedRobotCfgPPO : PPO训练配置(学习率、批次大小等)
from humanoid.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

# 核心类,用于管理所有训练任务
class TaskRegistry():
    def __init__(self):
        self.task_classes = {}  # 存储任务，例如 "x1_dh_stand"，"x1_dh_running",不过本项目只有一个任务x1_dh_stand
        self.env_cfgs = {}  # 环境的配置
        self.train_cfgs = {}  # 训练的配置
    
    # 将一个训练任务注册到系统中。例如注册一个"站立"任务,需要提供:
    # - 任务名称(如"stand")
    # - 环境类(定义机器人如何与环境交互)
    # - 环境配置(机器人参数、奖励函数权重等)
    # - 训练配置(PPO算法参数)
    # 被调用为：task_registry.register( "x1_dh_stand", X1DHStandEnv, X1DHStandCfg(), X1DHStandCfgPPO() )
    def register(self, name: str, task_class: VecEnv, env_cfg: LeggedRobotCfg, train_cfg: LeggedRobotCfgPPO):
        # 建立三者之间的映射关系，通过名称索引
        self.task_classes[name] = task_class
        self.env_cfgs[name] = env_cfg  # 变成了X1DHStandCfg类
        self.train_cfgs[name] = train_cfg  # 变成了 X1DHStandCfgPPO 类
    
    # 根据任务名称返回对应的任务类
    def get_task_class(self, name: str) -> VecEnv:
        return self.task_classes[name]
    
    # 根据任务名称返回任务的环境配置和训练配置
    def get_cfgs(self, name) -> Tuple[LeggedRobotCfg, LeggedRobotCfgPPO]:
        train_cfg = self.train_cfgs[name]
        env_cfg = self.env_cfgs[name]
        # copy seed
        env_cfg.seed = train_cfg.seed
        return env_cfg, train_cfg
    
    # 非常重要的函数，创建一个训练环境,返回环境和配置
    def make_env(self, name, args=None, env_cfg=None) -> Tuple[VecEnv, LeggedRobotCfg]:
        """ Creates an environment either from a registered namme or from the provided config file.

        Args:
            name (string): Name of a registered env.
            args (Args, optional): Isaac Gym comand line arguments. If None get_args() will be called. Defaults to None.
            env_cfg (Dict, optional): Environment config file used to override the registered config. Defaults to None.

        Raises:
            ValueError: Error if no registered env corresponds to 'name' 

        Returns:
            isaacgym.VecTaskPython: The created environment
            Dict: the corresponding config file
        """
        # 如果没有传入参数,调用 get_args() 获取命令行参数(如使用CPU还是GPU)
        if args is None:
            args = get_args()
        # 检查任务是否已注册,如果没注册就报错
        # 此时x1_dh_stand已经在task_classes中了，因为train.py里面的from humanoid.envs import *就已经调用了__init__.py，实现了任务注册
        # 因此这里命令行必须是python train.py --task x1_dh_stand --headless --num_envs 4096
        if name in self.task_classes:
            task_class = self.get_task_class(name)
        else:
            raise ValueError(f"Task with name: {name} was not registered")
        # 如果没有传入配置,从注册表中加载（这里确实没有传入）
        if env_cfg is None:
            # 从self.env_cfgs取出具体的环境配置env_cfg
            env_cfg, _ = self.get_cfgs(name)
        # 用命令行参数覆盖配置文件中的设置,然后设置随机种子
        env_cfg, _ = update_cfg_from_args(env_cfg, None, args)
        set_seed(env_cfg.seed) # 这里env_cfg.seed是X1DHStandCfg类的seed属性，经过前面几次赋值，变成LeggedRobotCfgPPO.seed了，就是1

        # 将配置中的仿真参数(重力、时间步长等)转换为仿真器能接受的格式  (Isaac Gym参数)
        sim_params = {"sim": class_to_dict(env_cfg.sim)} # X1DHStandCfg.sim
        sim_params = parse_sim_params(args, sim_params)

        # 创建环境实例,传入: task_class就是X1DHStandEnv
        # - cfg : 环境配置(最新的包括命令行输入的)
        # - sim_params : 仿真参数
        # - physics_engine : 物理引擎类型
        # - sim_device : 运行设备(CPU/GPU)
        # - headless : 是否无界面运行(无界面训练更快)
        env = task_class(   cfg=env_cfg,
                            sim_params=sim_params,
                            physics_engine=args.physics_engine,
                            sim_device=args.sim_device,
                            headless=args.headless)
        self.env_cfg_for_wandb = env_cfg  # 可以这样直接赋值来 动态新增成员变量
        return env, env_cfg

    # 创建算法运行器方法,负责执行PPO等强化学习算法
    def make_alg_runner(self, env, name=None, args=None, train_cfg=None, log_root="default") -> Tuple[DHOnPolicyRunner, LeggedRobotCfgPPO]:
        """ Creates the training algorithm  either from a registered namme or from the provided config file.

        Args:
            env (isaacgym.VecTaskPython): The environment to train (TODO: remove from within the algorithm)
            name (string, optional): Name of a registered env. If None, the config file will be used instead. Defaults to None.
            args (Args, optional): Isaac Gym comand line arguments. If None get_args() will be called. Defaults to None.
            train_cfg (Dict, optional): Training config file. If None 'name' will be used to get the config file. Defaults to None.
            log_root (str, optional): Logging directory for Tensorboard. Set to 'None' to avoid logging (at test time for example). 
                                      Logs will be saved in <log_root>/<date_time>_<run_name>. Defaults to "default"=<path_to_LEGGED_GYM>/logs/<experiment_name>.

        Raises:
            ValueError: Error if neither 'name' or 'train_cfg' are provided
            Warning: If both 'name' or 'train_cfg' are provided 'name' is ignored

        Returns:
            PPO: The created algorithm
            Dict: the corresponding config file
        """
        # if no args passed get command line arguments
        if args is None:
            args = get_args()
        # if config files are passed use them, otherwise load from the name
        if train_cfg is None:
            if name is None:
                raise ValueError("Either 'name' or 'train_cfg' must be not None")
            # 1. 加载训练配置
            # load config files
            _, train_cfg = self.get_cfgs(name)  # 就是LeggedRobotCfgPPO
        else:
            if name is not None:
                print(f"'train_cfg' provided -> Ignoring 'name={name}'")
        # override cfg from args (if specified)
        _, train_cfg = update_cfg_from_args(None, train_cfg, args)

        # 获取当前时间，创建以日期为名称的训练权重保存文件夹
        current_date_time_str = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        if log_root=="default":
            log_root = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported_data')
            log_dir = os.path.join(log_root, current_date_time_str + train_cfg.runner.run_name)
        elif log_root is None:
            log_dir = None
        else:
            log_dir = os.path.join(log_root, current_date_time_str + train_cfg.runner.run_name)
        
        # 将配置类转换为字典,合并环境和训练配置
        train_cfg_dict = class_to_dict(train_cfg)
        env_cfg_dict = class_to_dict(self.env_cfg_for_wandb) # 将环境配置转为字典
        all_cfg = {**train_cfg_dict, **env_cfg_dict}  # 合并
        
        # 根据配置中的类名动态创建Runner,传入环境、配置、日志目录和设备
        runner_class = eval(train_cfg_dict["runner_class_name"])   # ‘DHOnPolicyRunner’
        # 重要：创建DHOnPolicyRunner实例,传入环境、配置、日志目录和设备，是整个PPO算法的 训练核心控制器
        runner = runner_class(env, all_cfg, log_dir, device=args.rl_device) 
        # save resume path before creating a new log_dir
        resume = train_cfg.runner.resume

        # 如果设置了 resume=True ,加载之前保存的模型继续训练(断点续训)
        if resume:
            # load previously trained model
            resume_path = get_load_path(log_root, load_run=train_cfg.runner.load_run, checkpoint=train_cfg.runner.checkpoint)
            print(f"Loading model from: {resume_path}")
            runner.load(resume_path, load_optimizer=False)
        # 返回创建的算法对象，训练配置，权重保存目录
        return runner, train_cfg, log_dir

# 创建一个全局的 task_registry 对象,整个程序都可以使用它来注册和获取任务
task_registry = TaskRegistry()