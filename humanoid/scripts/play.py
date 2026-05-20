# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2021 ETH Zurich, Nikita Rudin
# SPDX-FileCopyrightText: Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# ... (此处省略许可证声明文本，保持原样) ...

# Copyright (c) 2024, AgiBot Inc. All rights reserved.

import os
import cv2  # OpenCV 用于视频录制
import numpy as np
from isaacgym import gymapi  # Isaac Gym 核心 API
from humanoid import LEGGED_GYM_ROOT_DIR

# 导入自定义的环境、工具类、任务注册表等
from humanoid.envs import *
from humanoid.utils import  get_args, export_policy_as_jit, task_registry, Logger
from isaacgym.torch_utils import *

import torch
from datetime import datetime

import pygame  # 用于读取手柄 (Joystick) 输入
from threading import Thread  # 用于开启独立线程读取手柄，避免阻塞主物理仿真循环

# 全局变量：用于存储手柄下发的线速度(x, y)和角速度(yaw)指令
x_vel_cmd, y_vel_cmd, yaw_vel_cmd = 0.0, 0.0, 0.0
joystick_use = True       # 是否启用手柄控制
joystick_opened = False   # 手柄是否成功打开的标志位

# ======================== 手柄控制模块 ========================
if joystick_use:
    pygame.init() # 初始化 pygame
    try:
        # 尝试获取并初始化第一个手柄 (索引为 0)
        joystick = pygame.joystick.Joystick(0)
        joystick.init()
        joystick_opened = True
    except Exception as e:
        print(f"无法打开手柄：{e}")
        
    # 手柄读取线程的退出标志
    exit_flag = False

    def handle_joystick_input():
        """ 手柄输入处理线程函数 """
        global exit_flag, x_vel_cmd, y_vel_cmd, yaw_vel_cmd, head_vel_cmd
        
        while not exit_flag:
            # 获取 pygame 的事件队列，这一步是必须的，否则手柄状态不会更新
            pygame.event.get()
            
            # 更新机器人的控制指令 (具体轴号视手柄型号而定，这里通常对应 Xbox/PS 手柄)
            # 轴1通常是左摇杆上下 (控制前后 x 速度)，负号是因为手柄推上通常是负值
            x_vel_cmd = -joystick.get_axis(1) * 1
            # 轴0通常是左摇杆左右 (控制左右 y 速度)
            y_vel_cmd = -joystick.get_axis(0) * 1
            # 轴3通常是右摇杆左右 (控制自转 yaw 角速度)
            yaw_vel_cmd = -joystick.get_axis(3) * 1
            
            # 延时 100 毫秒，控制读取频率为 10Hz
            pygame.time.delay(100)

    # 如果手柄成功打开且允许使用，则启动独立的子线程来轮询手柄状态
    if joystick_opened and joystick_use:
        joystick_thread = Thread(target=handle_joystick_input)
        joystick_thread.start()

# ======================== 主播放测试模块 ========================
def play(args):
    """
    加载模型并运行仿真环境进行测试播放的主函数。
    """
    # 从任务注册表中获取当前指定任务的环境配置(env_cfg)和训练配置(train_cfg)
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    
    # ---------------- 覆盖环境配置 (为测试模式定制) ----------------
    # 限制并行环境的数量最多为 10，因为测试时不需要像训练那样开几千个环境
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 10)
    # 强制将地形设置为纯平地 ('plane')，方便观察机器人的基准表现
    env_cfg.terrain.mesh_type = 'plane'
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.max_init_terrain_level = 5
    # 将单个回合(episode)的时间设得非常长 (1000秒)，防止测试时频繁重置
    env_cfg.env.episode_length_s = 1000
    
    # 关闭所有的域随机化 (Domain Randomization) 和噪声注入。
    # 训练时开启这些是为了鲁棒性，测试(Play)时为了观察纯净的策略表现，通常全部关闭。
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False 
    env_cfg.domain_rand.push_robots = False 
    env_cfg.domain_rand.continuous_push = False 
    env_cfg.domain_rand.randomize_base_mass = False 
    env_cfg.domain_rand.randomize_com = False 
    env_cfg.domain_rand.randomize_gains = False 
    env_cfg.domain_rand.randomize_torque = False 
    env_cfg.domain_rand.randomize_link_mass = False 
    env_cfg.domain_rand.randomize_motor_offset = False 
    env_cfg.domain_rand.randomize_joint_friction = False
    env_cfg.domain_rand.randomize_joint_damping = False
    env_cfg.domain_rand.randomize_joint_armature = False
    env_cfg.domain_rand.randomize_lag_timesteps = False
    
    env_cfg.noise.curriculum = False
    # 关闭绝对朝向控制，测试时通常直接控制角速度
    env_cfg.commands.heading_command = False

    # 固定随机种子，保证每次测试表现一致
    train_cfg.seed = 123145
    print("train_cfg.runner_class_name:", train_cfg.runner_class_name)

    # 第一步：创建环境对象（使用前面修改过的配置）
    # 准备环境，实例化 Isaac Gym 环境
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    # 设置查看器(Viewer)的初始相机视角
    env.set_camera(env_cfg.viewer.pos, env_cfg.viewer.lookat)

    # ---------------- 加载策略网络模型 ----------------
    # 第二步：创建算法Runner器对象
    # 强制设为加载模式，加载已经训练好的权重
    train_cfg.runner.resume = True
    # 实例化算法运行器 (PPO Runner)
    ppo_runner, train_cfg, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    # 提取用于推理(Inference)的策略网络 (Actor)
    policy = ppo_runner.get_inference_policy(device=env.device)
    
    # ---------------- 模型导出 (用于部署) ----------------
    current_date_str = datetime.now().strftime('%Y-%m-%d')
    current_time_str = datetime.now().strftime('%H-%M-%S')
    # 将策略网络从py转为c++
    if EXPORT_POLICY:
        # 将 PyTorch 模型导出为 TorchScript (.jit) 文件，这样就能直接在实车上的 C++ 控制框架中运行
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, '0_exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)

    # ---------------- 日志与渲染录制设置 ----------------
    # 初始化日志记录器，记录频率基于控制策略频率
    logger = Logger(env_cfg.sim.dt * env_cfg.control.decimation)
    robot_index = 0 # 选择记录第 0 号机器人的数据
    joint_index = 5 # 选择记录第 5 号关节的数据 (未在下方强制使用)
    stop_state_log = 1000 # 记录 1000 步数据后停止记录并绘制图表
    
    if RENDER:
        # 开启第一人称/跟随视角视频录制
        camera_properties = gymapi.CameraProperties()
        camera_properties.width = 1920
        camera_properties.height = 1080
        # 在第 0 个环境中创建一个相机传感器
        h1 = env.gym.create_camera_sensor(env.envs[0], camera_properties)
        # 相机相对机身的位置偏移
        camera_offset = gymapi.Vec3(1, -1, 0.5)
        # 相机的旋转姿态
        camera_rotation = gymapi.Quat.from_axis_angle(gymapi.Vec3(-0.3, 0.2, 1),
                                                    np.deg2rad(135))
        
        # 将相机绑定到机器人根节点（躯干）上，使其跟随机器人移动
        actor_handle = env.gym.get_actor_handle(env.envs[0], 0)
        body_handle = env.gym.get_actor_rigid_body_handle(env.envs[0], actor_handle, 0)
        env.gym.attach_camera_to_body(
            h1, env.envs[0], body_handle,
            gymapi.Transform(camera_offset, camera_rotation),
            gymapi.FOLLOW_POSITION)

        # 设置 OpenCV 视频编码器并准备视频文件保存路径
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_dir = os.path.join(LEGGED_GYM_ROOT_DIR, 'videos')
        experiment_dir = os.path.join(LEGGED_GYM_ROOT_DIR, 'videos', train_cfg.runner.experiment_name)
        dir = os.path.join(experiment_dir, datetime.now().strftime('%b%d_%H-%M-%S')+ args.run_name + '.mp4')
        if not os.path.exists(video_dir):
            os.makedirs(video_dir,exist_ok=True)
        if not os.path.exists(experiment_dir):
            os.makedirs(experiment_dir,exist_ok=True)
        # 实例化 VideoWriter，帧率设为 50Hz，分辨率 1080p
        video = cv2.VideoWriter(dir, fourcc, 50.0, (1920, 1080))
    
    # 获取初始环境观测值
    obs = env.get_observations()

    # 设置 numpy 打印格式，保留4位小数
    np.set_printoptions(formatter={'float': '{:0.4f}'.format})
    
    # ---------------- 仿真主循环 ----------------
    # 第三步：开始仿真主循环，每次循环执行一个环境步进
    for i in range(10*stop_state_log):
        
        # 将环境的观测值输入策略网络获取动作 (detach 切断反向传播梯度，节省显存加速推理)
        actions = policy(obs.detach()) 
        
        # 覆写环境的指令向量
        if FIX_COMMAND:
            # 如果使用固定指令，强制指定线速度和角速度
            env.commands[:, 0] = 0.5   # X轴线速度 0.5m/s
            env.commands[:, 1] = 0     # Y轴线速度
            env.commands[:, 2] = 0     # Z轴角速度
            env.commands[:, 3] = 0.
        else:
            # 使用手柄线程读取到的实时指令更新给环境
            env.commands[:, 0] = x_vel_cmd
            env.commands[:, 1] = y_vel_cmd
            env.commands[:, 2] = yaw_vel_cmd
            env.commands[:, 3] = 0.
        
        # 执行环境的物理仿真步进
        obs, critic_obs, rews, dones, infos = env.step(actions.detach())

        # 视频录制提取帧
        if RENDER:
            env.gym.fetch_results(env.sim, True)
            env.gym.step_graphics(env.sim)  # 更新图形数据
            env.gym.render_all_camera_sensors(env.sim) # 渲染相机
            # 从 GPU 获取相机图像并存入 CPU NumPy 数组
            img = env.gym.get_camera_image(env.sim, env.envs[0], h1, gymapi.IMAGE_COLOR)
            img = np.reshape(img, (1080, 1920, 4))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) # RGBA 转 BGR 以适应 OpenCV
            video.write(img[..., :3]) # 写入视频流

        # ---------------- 状态数据记录 (Data Logging) ----------------
        # 在指定的时间窗口内 (例如 200步 到 1000步)，提取各项参数用于绘图分析
        if i > stop_state_log*0.2 and i < stop_state_log:
            dict = {
                    'base_height' : env.root_states[robot_index, 2].item(), # 机身绝对高度
                    'foot_z_l' : env.rigid_state[robot_index,4,2].item(), # 左脚Z坐标 (假设索引4)
                    'foot_z_r' : env.rigid_state[robot_index,9,2].item(), # 右脚Z坐标 (假设索引9)
                    'foot_forcez_l' : env.contact_forces[robot_index,4,2].item(), # 左脚接触力
                    'foot_forcez_r' : env.contact_forces[robot_index,9,2].item(), # 右脚接触力
                    'base_vel_x': env.base_lin_vel[robot_index, 0].item(), # 真实X轴线速度
                    'command_x': x_vel_cmd, # 目标X轴指令速度
                    'base_vel_y':  env.base_lin_vel[robot_index, 1].item(),
                    'command_y': y_vel_cmd,
                    'base_vel_z':  env.base_lin_vel[robot_index, 2].item(),
                    'base_vel_yaw':  env.base_ang_vel[robot_index, 2].item(),
                    'command_yaw': yaw_vel_cmd,
                    'dof_pos_target': actions[robot_index, 0].item() * env.cfg.control.action_scale,
                    'dof_pos': env.dof_pos[robot_index, 0].item(),
                    'dof_vel': env.dof_vel[robot_index, 0].item(),
                    'dof_torque': env.torques[robot_index, 0].item(),
                    'command_sin': obs[0,0].item(), # 当前周期的相位特征 (sin)
                    'command_cos': obs[0,1].item(), # 当前周期的相位特征 (cos)
                }

            # 遍历记录所有关节的 目标位置
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_pos_target[{i}]'] = actions[robot_index, i].item() * env.cfg.control.action_scale,

            # 遍历记录所有关节的 实际位置
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_pos[{i}]'] = env.dof_pos[robot_index, i].item(),

            # 遍历记录所有关节的 实际输出扭矩
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_torque[{i}]'] = env.torques[robot_index, i].item(),

            # 遍历记录所有关节的 实际角速度
            for i in range(env_cfg.env.num_actions):
                dict[f'dof_vel[{i}]'] = env.dof_vel[robot_index, i].item(),

            logger.log_states(dict=dict)
        
        # 刚好达到记录终点时，调用绘制函数生成波形图 (通过 matplotlib 展示)
        elif _== stop_state_log: # 注意：原脚本这里有个变量名拼写，应是 i == stop_state_log
            logger.plot_states()
        elif i == stop_state_log:
            logger.plot_states()

        # ====================== 终端打印日志 ======================
        if infos["episode"]:
            num_episodes = torch.sum(env.reset_buf).item()
            if num_episodes>0:
                # 打印整个回合累积的各项奖励项
                logger.log_rewards(infos["episode"], num_episodes)

    # 结束循环后释放视频文件柄
    if RENDER:
        video.release()

if __name__ == '__main__':
    # 播放模式功能的全局开关设定
    EXPORT_POLICY = False  # 是否导出模型为 JIT 格式
    RENDER = False         # 是否通过附着在机身的摄像机录制第一人称/追背视角的视频
    FIX_COMMAND = False    # 是否弃用手柄控制，采用写死的恒定固定指令测试
    
    args = get_args()
    play(args)