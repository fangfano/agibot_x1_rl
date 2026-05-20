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
import copy
import torch
import numpy as np
import random
from isaacgym import gymapi
from isaacgym import gymutil

from humanoid import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

# 配置类转字典：将Python配置类递归转换为字典格式
# # 输入：配置类
# class Config:
#     class env:
#         num_envs = 4096
#         num_actions = 12

# # 输出：字典
# {
#     'env': {
#         'num_envs': 4096,
#         'num_actions': 12
#     }
# }
def class_to_dict(obj) -> dict:
    # 如果对象没有__dict__属性（不是类实例），直接返回
    if not hasattr(obj, "__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_"): # 跳过私有属性
            continue
        element = []
        val = getattr(obj, key)
        if isinstance(val, list):  # 处理列表
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val)  # 递归转换
        result[key] = element
    return result

# 将字典中的值递归更新到配置类中（与上一个函数相反）
def update_class_from_dict(obj, dict):
    for key, val in dict.items():
        attr = getattr(obj, key, None)
        if isinstance(attr, type): # 如果是嵌套类，递归更新
            update_class_from_dict(attr, val)
        else:
            setattr(obj, key, val)
    return

# 确保训练的可复现性，设置所有随机数生成器的种子
def set_seed(seed):
    if seed == -1: # -1表示随机生成种子
        seed = np.random.randint(0, 10000)
    print("Setting seed: {}".format(seed))
    # 设置Python随机数生成器
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 设置cuDNN以确保可复现性
    # For cudnn backend to ensure reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 仿真参数解析：将配置文件和命令行参数转换为Isaac Gym的仿真参数对象
# 在 task_registry.py 中创建环境前调用，根据配置文件和命令行参数设置仿真参数
def parse_sim_params(args, cfg):
    # code from Isaac Gym Preview 2
    # initialize sim params
    sim_params = gymapi.SimParams()  # 创建Isaac Gym的SimParams对象

    # set some values from args  # 根据物理引擎类型设置参数
    if args.physics_engine == gymapi.SIM_FLEX:
        if args.device != "cpu":
            print("WARNING: Using Flex with GPU instead of PHYSX!")
    elif args.physics_engine == gymapi.SIM_PHYSX:
        sim_params.physx.use_gpu = args.use_gpu  # 是否使用GPU加速
        sim_params.physx.num_subscenes = args.subscenes
    sim_params.use_gpu_pipeline = args.use_gpu_pipeline

    # if sim options are provided in cfg, parse them and update/override above:
    if "sim" in cfg:  # 如果配置文件中有sim配置，解析并更新
        gymutil.parse_sim_config(cfg["sim"], sim_params)

    # 如果命令行指定了线程数，覆盖配置
    # Override num_threads if passed on the command line
    if args.physics_engine == gymapi.SIM_PHYSX and args.num_threads > 0:
        sim_params.physx.num_threads = args.num_threads

    return sim_params

# 获取模型加载路径：智能查找要加载的模型文件路径
def get_load_path(root, load_run=-1, checkpoint=-1):
    try:
        runs = os.listdir(root)
        runs.sort()
        if "exported" in runs:
            runs.remove("exported")
        last_run = os.path.join(root, runs[-1])
    except:
        raise ValueError("No runs in this directory: " + root)
    if load_run == -1:
        load_run = last_run
    else:
        load_run = os.path.join(root, load_run)

    if checkpoint == -1:
        models = [file for file in os.listdir(load_run) if "model" in file]
        models.sort(key=lambda m: "{0:0>15}".format(m))
        model = models[-1]
    else:
        model = "model_{}.pt".format(checkpoint)

    load_path = os.path.join(load_run, model)
    return load_path

# 用命令行参数覆盖配置文件中的值
def update_cfg_from_args(env_cfg, cfg_train, args):
    # 环境配置相关的
    # seed
    if env_cfg is not None:
        # num envs
        if args.num_envs is not None:
            env_cfg.env.num_envs = args.num_envs

    # 训练算法相关的
    if cfg_train is not None:
        if args.seed is not None:
            cfg_train.seed = args.seed
        # alg runner parameters
        if args.max_iterations is not None:
            cfg_train.runner.max_iterations = args.max_iterations
        if args.resume:
            cfg_train.runner.resume = args.resume
        if args.experiment_name is not None:
            cfg_train.runner.experiment_name = args.experiment_name
        if args.run_name is not None:
            cfg_train.runner.run_name = args.run_name
        if args.load_run is not None:
            cfg_train.runner.load_run = args.load_run
        if args.checkpoint is not None:
            cfg_train.runner.checkpoint = args.checkpoint

    return env_cfg, cfg_train



# 解析Isaac Gym标准参数 + 自定义训练参数
# - 合并参数 ：把自定义参数custom_parameters + Isaac Gym 自带的标准参数（如 --sim_device 、 --physics_engine ）合并
# - 解析命令行 ：读取 sys.argv （你在终端输入的命令），把字符串转换成结构化的对象
# ### 最后一起返回 args 
# python scripts/train.py \
#     --task=x1_dh_stand \
#     --headless \
#     --sim_device=cuda:0 \
#     --physics_engine=physx \
#     --num_envs=4096

# 解析后的 args 对象：
# args.task = "x1_dh_stand"              # 自定义参数
# args.headless = True                   # 自定义参数
# args.num_envs = 4096                   # 自定义参数
# args.sim_device = "cuda:0"             # 对齐后的参数
# args.sim_device_id = 0                 # 对齐后的参数
# args.physics_engine = gymapi.SIM_PHYSX # Isaac Gym标准参数
# args.use_gpu = True                    # Isaac Gym标准参数
def get_args():
    custom_parameters = [
        {
            "name": "--task",
            "type": str,
            "default": "XBotL_free",
            "help": "Resume training or start testing from a checkpoint. Overrides config file if provided.",
        },
        {
            "name": "--resume",
            "action": "store_true",
            "default": False,           # 默认值
            "help": "Resume training from a checkpoint",
        },
        {
            "name": "--experiment_name",
            "type": str,
            "help": "Name of the experiment to run or load. Overrides config file if provided.",
        },
        {
            "name": "--run_name",
            "type": str,
            "help": "Name of the run. Overrides config file if provided.",
        },
        {
            "name": "--load_run",
            "type": str,
            "help": "Name of the run to load when resume=True. If -1: will load the last run. Overrides config file if provided.",
        },
        {
            "name": "--checkpoint",
            "type": int,
            "help": "Saved model checkpoint number. If -1: will load the last checkpoint. Overrides config file if provided.",
        },
        {
            "name": "--headless",
            "action": "store_true",
            "default": False,
            "help": "Force display off at all times",
        },
        {
            "name": "--horovod",
            "action": "store_true",
            "default": False,
            "help": "Use horovod for multi-gpu training",
        },
        {
            "name": "--rl_device",
            "type": str,
            "default": "cuda:0",
            "help": "Device used by the RL algorithm, (cpu, gpu, cuda:0, cuda:1 etc..)",
        },
        {
            "name": "--num_envs",
            "type": int,
            "help": "Number of environments to create. Overrides config file if provided.",
        },
        {
            "name": "--seed",
            "type": int,
            "help": "Random seed. Overrides config file if provided.",
        },
        {
            "name": "--max_iterations",
            "type": int,
            "help": "Maximum number of training iterations. Overrides config file if provided.",
        },
    ]

    # 使用Isaac Gym的参数解析器
    # 将上面定义的自定义参数（ custom_parameters ）与Isaac Gym自带的标准参数合并解析 ，最终返回一个统一的 args 对象
    # saac Gym自带参数（不需要我们定义）：
    # --sim_device          # 仿真设备 (cpu/cuda:0)
    # --physics_engine      # 物理引擎 (physx/flex)
    # --num_threads         # PhysX线程数
    # --use_gpu_pipeline    # 是否使用GPU流水线
    # --compute_device_id   # GPU设备ID
    # --subscenes           # 子场景数量
    args = gymutil.parse_arguments(
        description="RL Policy", custom_parameters=custom_parameters
    )

    # 参数名称对齐，做了别名映射 ，统一命名规范
    # name allignment
    args.sim_device_id = args.compute_device_id
    args.sim_device = args.sim_device_type
    if args.sim_device == "cuda":
        args.sim_device += f":{args.sim_device_id}"
    return args

# 将训练好的策略网络导出为TorchScript格式，用于部署
def export_policy_as_jit(actor_critic, path):
    os.makedirs(path, exist_ok=True)
    path = os.path.join(path, "policy_1.pt")
    model = copy.deepcopy(actor_critic.actor).to("cpu")
    traced_script_module = torch.jit.script(model)
    traced_script_module.save(path)
