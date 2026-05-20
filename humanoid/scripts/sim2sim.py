# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2021 ETH Zurich, Nikita Rudin
# SPDX-FileCopyrightText: Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# ... (此处省略许可证声明文本，保持原样) ...

# Copyright (c) 2024, AgiBot Inc. All rights reserved.

import math
import numpy as np
import mujoco, mujoco_viewer # 导入 MuJoCo 物理引擎及其官方可视化工具
from collections import deque
from scipy.spatial.transform import Rotation as R # 用于四元数和欧拉角的转换计算
from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.envs import *
from humanoid.utils import  Logger
import torch
import pygame # 用于读取手柄输入
from threading import Thread
from humanoid.utils.helpers import get_load_path
import os
import time

# 全局变量：手柄下发的速度指令
x_vel_cmd, y_vel_cmd, yaw_vel_cmd = 0.0, 0.0, 0.0
joystick_use = True
joystick_opened = False

# ======================== 手柄控制模块 ========================
# （该部分的逻辑与 play.py 中完全一致，通过子线程轮询读取游戏手柄输入）
if joystick_use:
    pygame.init()
    try:
        # 获取第0号手柄
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        joystick_opened = True
    except Exception as e:
        print(f"无法打开手柄：{e}")
    # 线程退出标志
    exit_flag = False

    def handle_joystick_input():
        global exit_flag, x_vel_cmd, y_vel_cmd, yaw_vel_cmd, head_vel_cmd
        
        while not exit_flag:
            pygame.event.get()
            # 映射手柄摇杆到线速度和角速度
            x_vel_cmd = -joystick.get_axis(1) * 1
            y_vel_cmd = -joystick.get_axis(0) * 1
            yaw_vel_cmd = -joystick.get_axis(3) * 1
            pygame.time.delay(100) # 10Hz 的读取频率

    if joystick_opened and joystick_use:
        joystick_thread = Thread(target=handle_joystick_input)
        joystick_thread.start()

# 定义一个简单的指令类（备用）
class cmd:
    vx = 0.0
    vy = 0.0
    dyaw = 0.0

# ---------------- 数学辅助函数 ----------------
def quaternion_to_euler_array(quat):
    """ 将四元数 [x, y, z, w] 转换为欧拉角 [Roll, Pitch, Yaw]，返回 NumPy 数组格式 """
    x, y, z, w = quat
    
    # 计算 Roll (绕 x 轴旋转)
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)
    
    # 计算 Pitch (绕 y 轴旋转)
    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch_y = np.arcsin(t2)
    
    # 计算 Yaw (绕 z 轴旋转)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)
    
    return np.array([roll_x, pitch_y, yaw_z])

# ---------------- 传感器观测函数 ----------------
def get_obs(data,model):
    '''
    从 MuJoCo 的数据结构中提取物理状态，模拟真实机器人的传感器（编码器、IMU等）读数。
    这里的返回值必须与 Isaac Gym 训练时 feed 给网络的 observation 格式高度一致。
    '''
    # 获取所有关节的位置 (q) 和 速度 (dq)
    q = data.qpos.astype(np.double)
    dq = data.qvel.astype(np.double)
    
    # 从 MuJoCo 预先定义的 'body-orientation' 传感器中获取机身的四元数姿态
    quat = data.sensor('body-orientation').data[[1, 2, 3, 0]].astype(np.double)
    r = R.from_quat(quat) # 实例化旋转矩阵
    
    # 获取机身在世界坐标系下的线速度，并逆旋转到机身局部坐标系下
    v = r.apply(data.qvel[:3], inverse=True).astype(np.double)  
    
    # 从 IMU 传感器获取机身角速度 (局部坐标系)
    omega = data.sensor('body-angular-velocity').data.astype(np.double)
    
    # 将世界坐标系下的绝对重力向量 [0, 0, -1] 逆投影到机身局部坐标系下
    gvec = r.apply(np.array([0., 0., -1.]), inverse=True).astype(np.double)
    
    # 遍历模型中的所有刚体，提取左右脚的 Z 轴高度和接触力，以及躯干位置 (用于调试和画图)
    foot_positions = []
    foot_forces = []
    for i in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        # 通过名字匹配足底/脚踝部件
        if '5_link' or 'ankle_roll' in body_name:  
            foot_positions.append(data.xpos[i][2].copy().astype(np.double)) # 世界坐标Z轴高度
            foot_forces.append(data.cfrc_ext[i][2].copy().astype(np.double)) # Z轴受到地面的外部接触力
        # 匹配躯干/基座部件
        if 'base_link' or 'waist_link' in body_name:  
            base_pos = data.xpos[i][:3].copy().astype(np.double)
            
    return (q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces)

# ---------------- 底层 PD 控制器 ----------------
def pd_control(target_q, q, kp, target_dq, dq, kd, cfg):
    '''
    实现底层关节的 Proportional-Derivative (PD) 比例微分控制器。
    根据目标位置、当前位置和速度，计算并输出期望电机扭矩。
    公式: Torque = Kp * (目标位置 + 默认静止位置 - 当前位置) - Kd * 当前速度
    '''
    torque_out = (target_q + cfg.robot_config.default_dof_pos - q ) * kp - dq * kd
    return torque_out


# ---------------- MuJoCo 主仿真循环 ----------------
def run_mujoco(policy, cfg, env_cfg):
    """
    使用提取出来的 PyTorch policy 在 MuJoCo 中运行闭环仿真。
    """
    Run the Mujoco simulation using the provided policy and configuration.

    Args:
        policy: The policy used for controlling the simulation.
        cfg: The configuration object containing simulation settings.

    Returns:
        None
    """
    """
    print("Load mujoco xml from:", cfg.sim_config.mujoco_model_path)
    # 根据 XML 路径加载 MuJoCo 物理模型 (MJCF 格式更适合 MuJoCo 原生)
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    # 设定底层物理仿真的步长 dt (通常非常小，比如 0.001s 即 1000Hz)
    model.opt.timestep = cfg.sim_config.dt
    # 实例化运行时的数据结构，包含了实时状态
    data = mujoco.MjData(model)
    
    # 将模型中的驱动关节初始化到默认的站立姿态角
    num_actuated_joints = env_cfg.env.num_actions  
    data.qpos[-num_actuated_joints:] = cfg.robot_config.default_dof_pos

    # 预先跑一步物理仿真让它稳定
    mujoco.mj_step(model, data)
    
    # 启动 3D 可视化窗口
    viewer = mujoco_viewer.MujocoViewer(model, data)
    
    # 初始化变量
    target_q = np.zeros((env_cfg.env.num_actions), dtype=np.double)
    action = np.zeros((env_cfg.env.num_actions), dtype=np.double)

    # 构造历史观测的滑动窗口队列 (Deque)，用全 0 矩阵填充初始状态
    hist_obs = deque()
    for _ in range(env_cfg.env.frame_stack):
        hist_obs.append(np.zeros([1, env_cfg.env.num_single_obs], dtype=np.double))

    count_lowlevel = 1
    logger = Logger(cfg.sim_config.dt)
    stop_state_log = 40000 # 日志记录长度

    np.set_printoptions(formatter={'float': '{:0.4f}'.format})

    # 主循环 (根据总仿真时长和步长算出循环次数)
    for _ in range(int(cfg.sim_config.sim_duration / cfg.sim_config.dt)):
        
        # 1. 从底层获取传感器物理观测
        q, dq, quat, v, omega, gvec, base_pos, foot_positions, foot_forces = get_obs(data,model)
        # 只取被驱动的关节的数据 (排除 floating base/root joint 本身的6个自由度)
        q = q[-env_cfg.env.num_actions:]
        dq = dq[-env_cfg.env.num_actions:]
        
        base_z = base_pos[2]
        foot_z = foot_positions
        foot_force_z = foot_forces
        
        # =========================================================
        # 核心逻辑：降采样 (Decimation)。
        # 物理引擎跑得很快 (例如 1000Hz)，但策略网络推理很慢 (例如 100Hz)。
        # 因此通过 count_lowlevel % decimation == 0 决定是否执行神经网络推理
        # =========================================================
        if count_lowlevel % cfg.sim_config.decimation == 0:
            
            ####### 处理纯站立模式的相位逻辑 #######
            if hasattr(env_cfg.commands,"sw_switch"):
                vel_norm = np.sqrt(x_vel_cmd**2 + y_vel_cmd**2 + yaw_vel_cmd**2)
                # 如果指令速度极小，强制不走相位（停顿）
                if env_cfg.commands.sw_switch and vel_norm <= env_cfg.commands.stand_com_threshold:
                    count_lowlevel = 0
                    
            # 2. 组装神经网络的输入特征向量 (Observation)
            obs = np.zeros([1, env_cfg.env.num_single_obs], dtype=np.float32)
            
            # 四元数转欧拉角并归一化到 [-pi, pi]
            eu_ang = quaternion_to_euler_array(quat)
            eu_ang[eu_ang > math.pi] -= 2 * math.pi

            # 根据训练时的定义构建单步观测向量：[相位正弦, 相位余弦, 指令X, 指令Y, 指令Yaw, 关节位置, 关节速度, 历史动作, 机身角速度, 机身姿态]
            if env_cfg.env.num_commands == 5:
                obs[0, 0] = math.sin(2 * math.pi * count_lowlevel * cfg.sim_config.dt  / env_cfg.rewards.cycle_time)
                obs[0, 1] = math.cos(2 * math.pi * count_lowlevel * cfg.sim_config.dt  / env_cfg.rewards.cycle_time)
                obs[0, 2] = x_vel_cmd * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 3] = y_vel_cmd * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 4] = yaw_vel_cmd * env_cfg.normalization.obs_scales.ang_vel
            if env_cfg.env.num_commands == 3:
                obs[0, 0] = x_vel_cmd * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 1] = y_vel_cmd * env_cfg.normalization.obs_scales.lin_vel
                obs[0, 2] = yaw_vel_cmd * env_cfg.normalization.obs_scales.ang_vel
                
            # 缩放真实物理数据以匹配网络输入
            obs[0, env_cfg.env.num_commands:env_cfg.env.num_commands+env_cfg.env.num_actions] = (q - cfg.robot_config.default_dof_pos) * env_cfg.normalization.obs_scales.dof_pos
            obs[0, env_cfg.env.num_commands+env_cfg.env.num_actions:env_cfg.env.num_commands+2*env_cfg.env.num_actions] = dq * env_cfg.normalization.obs_scales.dof_vel
            obs[0, env_cfg.env.num_commands+2*env_cfg.env.num_actions:env_cfg.env.num_commands+3*env_cfg.env.num_actions] = action
            obs[0, env_cfg.env.num_commands+3*env_cfg.env.num_actions:env_cfg.env.num_commands+3*env_cfg.env.num_actions+3] = omega
            obs[0, env_cfg.env.num_commands+3*env_cfg.env.num_actions+3:env_cfg.env.num_commands+3*env_cfg.env.num_actions+6] = eu_ang
            
            ####### 如果有站立标志位，附加上去 #######
            if env_cfg.env.add_stand_bool:
                vel_norm = np.sqrt(x_vel_cmd**2 + y_vel_cmd**2 + yaw_vel_cmd**2)
                stand_command = (vel_norm <= env_cfg.commands.stand_com_threshold)
                obs[0, -1] = stand_command
            
            print(x_vel_cmd, y_vel_cmd, yaw_vel_cmd)

            # 裁切异常数据
            obs = np.clip(obs, -env_cfg.normalization.clip_observations, env_cfg.normalization.clip_observations)

            # 将组装好的单步特征压入历史队列，并弹出最旧的数据
            hist_obs.append(obs)
            hist_obs.popleft()

            # 将 66 帧历史堆叠拼接成一个超长的一维张量，作为网络的最终输入
            policy_input = np.zeros([1, env_cfg.env.num_observations], dtype=np.float32)
            for i in range(env_cfg.env.frame_stack):
                policy_input[0, i * env_cfg.env.num_single_obs : (i + 1) * env_cfg.env.num_single_obs] = hist_obs[i][0, :]
            
            # 3. 将堆叠好的特征转换为 PyTorch Tensor，送入 .jit 模型推理出动作 Action
            action[:] = policy(torch.tensor(policy_input))[0].detach().numpy()
            # 裁切动作
            action = np.clip(action, -env_cfg.normalization.clip_actions, env_cfg.normalization.clip_actions)
            # 通过 action_scale 将网络输出 (-1到1) 映射为实际的目标角度增量
            target_q = action * env_cfg.control.action_scale

        # 无论神经网络有没有更新(Decimation空窗期)，这一步的物理计算都是执行的
        target_dq = np.zeros((env_cfg.env.num_actions), dtype=np.double)
        
        # 4. 生成 PD 控制力矩 (由于模型输出频率低，中间的几步依靠 PD 抑制高频物理扰动)
        tau = pd_control(target_q, q, cfg.robot_config.kps,
                        target_dq, dq, cfg.robot_config.kds, cfg) 
        # 施加电机最大扭矩限制保护
        tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit) 
        
        # 将力矩下发给 MuJoCo 数据结构
        data.ctrl = tau
        applied_tau = data.actuator_force

        # 5. 执行一步 MuJoCo 底层刚体动力学仿真！
        mujoco.mj_step(model, data)
        # 渲染 3D 界面
        viewer.render()

        count_lowlevel += 1
        
        # ---------------- 日志记录模块 ----------------
        idx = 5 # 示例记录第5号关节（通常是膝盖或髋部）
        dof_pos_target = target_q + cfg.robot_config.default_dof_pos
        if _ < stop_state_log:
            # 组装待记录的数据字典
            dict = {
                    'base_height': base_z,
                    'foot_z_l': foot_z[0],
                    'foot_z_r': foot_z[1],
                    'foot_forcez_l': foot_force_z[0],
                    'foot_forcez_r': foot_force_z[1],
                    'base_vel_x': v[0],
                    'command_x': x_vel_cmd,
                    'base_vel_y': v[1],
                    'command_y': y_vel_cmd,
                    'base_vel_z': v[2],
                    'base_vel_yaw': omega[2],
                    'command_yaw': yaw_vel_cmd,
                    'dof_pos_target': dof_pos_target[idx],
                    'dof_pos': q[idx],
                    'dof_vel': dq[idx],
                    'dof_torque': applied_tau[idx],
                    'cmd_dof_torque': tau[idx],
                }

            # 追加各个关节的数据
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_pos_target[{i}]'] = dof_pos_target[i].item()
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_pos[{i}]'] = q[i].item()
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_torque[{i}]'] = applied_tau[i].item()
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_vel[{i}]'] = dq[i].item()
                
            logger.log_states(dict=dict)
        
        # 到达预定记录步数，弹窗显示曲线图
        elif _== stop_state_log:
            logger.plot_states()

    # 关闭 3D 渲染窗口
    viewer.close()


if __name__ == '__main__':
    import argparse

    # 命令行解析，必须传入所要运行的 task 名字
    parser = argparse.ArgumentParser(description='Deployment script.')
    parser.add_argument('--load_model', type=str,
                        help='Name of the run to load when resume=True. If -1: will load the last run. Overrides config file if provided.')
    parser.add_argument('--task', type=str, required=True,
                        help='task name.')
    args = parser.parse_args()
    
    # 获取任务相关的基准配置
    env_cfg, _ = task_registry.get_cfgs(name=args.task)

    # ========================================================
    # 定义用于 MuJoCo Sim2Sim 的专属局部配置类
    # ========================================================
    class Sim2simCfg():

        class sim_config:
            # 读取对应的 MJCF (.xml) 模型路径，MuJoCo 更偏向 XML 而不是 URDF
            mujoco_model_path = env_cfg.asset.xml_file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
            sim_duration = 100.0 # 仿真持续总时间 (秒)
            dt = 0.001           # 物理计算步长 1000Hz
            decimation = 10      # 控制降采样率，1000Hz/10 = 100Hz 神经网络推理频率

        class robot_config:
            # 提取原环境配置中的 Kp (刚度) 和 Kd (阻尼)，组装为长度等于动作维度的数组
            # 这里 *2 可能是适应特定双足机器人关节数量逻辑 (如左右腿复制)
            kps = np.array([env_cfg.control.stiffness[joint] for joint in env_cfg.control.stiffness.keys()]*2, dtype=np.double)
            kds = np.array([env_cfg.control.damping[joint] for joint in env_cfg.control.damping.keys()]*2, dtype=np.double)

            # 定义关节力矩的绝对输出限制 (500Nm对于人类形态电机已经很高)
            tau_limit = 500. * np.ones(env_cfg.env.num_actions, dtype=np.double)  

            # 默认电机位置 (从配置字典中提取出 numpy 数组格式)
            default_dof_pos = np.array(list(env_cfg.init_state.default_joint_angles.values()))

    # ---------------- 查找并加载 .jit 策略模型 ----------------
    root_path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', args.task, 'exported_policies')
    if args.load_model == None:
        # 如果未指定模型，自动找到按时间戳排序的最近的一个输出文件夹
        jit_path = os.listdir(root_path)
        jit_path.sort()
        model_path = os.path.join(root_path, jit_path[-1])
    else:
        model_path = os.path.join(root_path, args.load_model)
        
    # 找到里面编译好的 .pt 或 .jit 序列化文件
    jit_name = os.listdir(model_path)
    model_path = os.path.join(model_path,jit_name[-1])
    
    # 载入 PyTorch C++ / TorchScript 模型，与真车上部署读取的方式一模一样
    policy = torch.jit.load(model_path)
    print("Load model from:", model_path)

    # 启动 MuJoCo 仿真过程
    run_mujoco(policy, Sim2simCfg(), env_cfg)