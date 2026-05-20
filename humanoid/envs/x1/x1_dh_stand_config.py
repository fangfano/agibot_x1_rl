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

from humanoid.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

# 这个配置文件定义了机器人的所有参数，是理解整个系统的关键。
class X1DHStandCfg(LeggedRobotCfg):
    """
    Configuration class for the XBotL humanoid robot.
    XBotL 类人机器人的核心配置类
    """
    class env(LeggedRobotCfg.env):
        # 改变观测空间的维度配置
        frame_stack = 66      # 历史观测的总帧数（策略网络看到的总时间窗口）
        short_frame_stack = 5   # 短期历史观测帧的堆叠数（提供短期的动态信息如速度/加速度趋势）
        c_frame_stack = 3  # Critic网络使用的特权观测的历史帧数（用于非对称训练）
        num_single_obs = 47  # 机器人单步（当前时刻）的观测空间维度
        num_observations = int(frame_stack * num_single_obs)  # 总观测维度 = 历史帧数 * 单步观测维度
        single_num_privileged_obs = 73  # 单步特权观测的维度（包含摩擦力等不对外暴露的物理真值）
        single_linvel_index = 53  # 单步线速度在特权观测数组中的起始索引位置
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs)  # 总特权观测维度
        num_actions = 12  # 动作空间维度，对应机器人的 12 个驱动关节
        num_envs = 4096   # 并行仿真的环境/机器人数量
        episode_length_s = 24 # 每个回合(episode)的最大时长，单位为秒
        use_ref_actions = False # 是否使用参考动作（通常用于模仿学习）
        num_commands = 5 # 运动指令的维度大小 (正弦位置, 余弦位置, vx, vy, vz)

    # 安全配置（safety类），限制机器人的极端运动
    class safety:
        # safety factors (安全系数)
        pos_limit = 1.0     # 关节位置限制比例
        vel_limit = 1.0     # 关节速度限制比例
        torque_limit = 0.85 # 电机输出扭矩的最大限制比例（防止电机过载）

    # 资产配置（asset类），定义机器人的URDF/MJCF物理模型及连杆信息
    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/x1/urdf/x1.urdf' # URDF模型路径
        xml_file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/x1/mjcf/xyber_x1_flat.xml' # MJCF模型路径

        name = "x1" # 机器人名称
        foot_name = "ankle_roll"   # 脚部末端连杆的名称（用于索引接触力、判断足端是否着地）
        knee_name = "knee_pitch"  # 膝部连杆名称（用于判断膝盖是否碰撞）

        terminate_after_contacts_on = ['base_link']  # 若列表中的身体部位（如躯干 base_link）与地面接触，则直接终止当前 episode（视作摔倒）
        penalize_contacts_on = ["base_link"]  # 若列表中的部位发生接触，系统会给予惩罚（扣分）
        self_collisions = 0  # 自碰撞检测过滤开关：1 禁用, 0 启用。开启后可防止机器人的腿穿模穿透彼此。
        flip_visual_attachments = False # 是否翻转视觉附件（仅用于渲染）
        replace_cylinder_with_capsule = False # 是否使用胶囊体替换圆柱体作为碰撞体积（胶囊体计算更稳定）
        fix_base_link = False # 是否将躯干固定在半空中（通常在调试关节控制时设为True）

    # 地形配置（terrain类），定义机器人训练所在的地面环境
    class terrain(LeggedRobotCfg.terrain):
        # mesh_type = 'plane' # 纯平地
        mesh_type = 'trimesh' # 使用三角网格生成复杂地形
        curriculum = False    # 是否开启地形课程学习（此配置设为False，可能代表随机生成混合地形）
        # rough terrain only (仅在粗糙地形下生效):
        measure_heights = False # 是否开启周围高度扫描（类似于激光雷达生成的高度图输入）
        static_friction = 0.6   # 地面静摩擦系数
        dynamic_friction = 0.6  # 地面动摩擦系数
        terrain_length = 8.     # 每块独立地形块的长度 (8米)
        terrain_width = 8.      # 每块独立地形块的宽度 (8米)
        num_rows = 20  # 地形网格的总行数 (通常代表难度级别)
        num_cols = 20  # 地形网格的总列数 (通常代表地形种类)
        max_init_terrain_level = 5  # 初始化时允许投放机器人的最大地形难度等级
        platform = 3.  # 初始化原点平坦平台的尺寸 (3米)
        # 地形类型及其生成比例配置字典
        terrain_dict = {"flat": 0.3,            # 纯平地 30%
                        "rough flat": 0.2,      # 崎岖平地 20%
                        "slope up": 0.2,        # 上坡 20%
                        "slope down": 0.2,      # 下坡 20%
                        "rough slope up": 0.0,  # 崎岖上坡 0%
                        "rough slope down": 0.0,# 崎岖下坡 0%
                        "stairs up": 0.,        # 上楼梯 0%
                        "stairs down": 0.,      # 下楼梯 0%
                        "discrete": 0.1,        # 离散跳跃方块 10%
                        "wave": 0.0,}           # 波浪形地面 0%
        terrain_proportions = list(terrain_dict.values()) # 提取出的比例列表

        # 具体地形的几何参数范围限制
        rough_flat_range = [0.005, 0.01]  # 崎岖平地的高度起伏范围 [米]
        slope_range = [0, 0.1]   # 坡道的坡度范围 [弧度]
        rough_slope_range = [0.005, 0.02] # 崎岖坡道的高度起伏范围
        stair_width_range = [0.25, 0.25]  # 楼梯台阶的深度/宽度范围
        stair_height_range = [0.01, 0.1]  # 楼梯台阶的高度范围
        discrete_height_range = [0.0, 0.01] # 离散方块的高度落差范围
        restitution = 0. # 地面的恢复系数（0代表碰撞后完全没有弹性/不反弹）

    # 噪声配置（noise类），向观测数据中注入人工噪声，为了解决sim2real（仿真到现实）的gap
    class noise(LeggedRobotCfg.noise):
        add_noise = True     # 开启观测噪声
        noise_level = 1.5    # 整体噪声水平的缩放倍率

        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            # 下列参数代表各类传感器读数的标准差或最大噪声偏差
            dof_pos = 0.02          # 关节位置读取噪声 (弧度)
            dof_vel = 1.5           # 关节速度读取噪声 (弧度/秒)
            ang_vel = 0.2           # 机体角速度读取噪声（模拟陀螺仪误差）
            lin_vel = 0.1           # 机体线速度估计误差
            quat = 0.1              # 机体姿态四元数误差
            gravity = 0.05          # 投影重力向量误差
            height_measurements = 0.1 # 高度扫描误差（雷达测高误差）

    # 初始状态配置（init_state类），设定每次 episode 重置时的物理初始状态
    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.7] # 机体初始位置坐标 [x, y, z]，位于离地 0.7 米处落下

        default_joint_angles = {  # 各个关节的默认待机角度（当网络动作输出 action = 0.0 时的目标位置）[弧度]
            'left_hip_pitch_joint': 0.4,       # 左髋关节俯仰
            'left_hip_roll_joint': 0.05,       # 左髋关节横滚
            'left_hip_yaw_joint': -0.31,       # 左髋关节偏航
            'left_knee_pitch_joint': 0.49,     # 左膝关节俯仰
            'left_ankle_pitch_joint': -0.21,   # 左踝关节俯仰
            'left_ankle_roll_joint': 0.0,      # 左踝关节横滚
            'right_hip_pitch_joint': -0.4,     # 右髋关节俯仰
            'right_hip_roll_joint': -0.05,     # 右髋关节横滚
            'right_hip_yaw_joint': 0.31,       # 右髋关节偏航
            'right_knee_pitch_joint': 0.49,    # 右膝关节俯仰
            'right_ankle_pitch_joint': -0.21,  # 右踝关节俯仰
            'right_ankle_roll_joint': 0.0,     # 右踝关节横滚
        }

    # 底层控制参数（control类），连接神经网络动作输出与物理电机的关键
    class control(LeggedRobotCfg.control):
        # PD Drive parameters:
        control_type = 'P' # 'P' 表示纯位置控制（神经网络输出目标位置，通过PD控制器转换为扭矩）
        # 比例系数 Kp（刚度），值越大关节向目标位置运动的力度越大
        # 髋关节刚度        # 膝关节刚度（需要承重，设最大） # 踝关节刚度
        stiffness = {'hip_pitch_joint': 30, 'hip_roll_joint': 40,'hip_yaw_joint': 35,
                     'knee_pitch_joint': 100, 'ankle_pitch_joint': 35, 'ankle_roll_joint': 35}
        # 微分系数 Kd（阻尼），值越大对速度变化的抵抗力越强，防止震荡
        damping = {'hip_pitch_joint': 3, 'hip_roll_joint': 3.0,'hip_yaw_joint': 4, 
                   'knee_pitch_joint': 10, 'ankle_pitch_joint': 0.5, 'ankle_roll_joint': 0.5}

        # 动作缩放系数：物理目标角度 = action_scale * 神经网络输出动作 + 默认角度
        action_scale = 0.5
        # 降采样率：控制动作更新频率相对于物理仿真频率的比值。
        # 例如物理 dt=0.001(1000Hz)，decimation=10 则策略网络以 100Hz 运行。
        decimation = 10  

    # 模拟物理引擎配置（sim类）
    class sim(LeggedRobotCfg.sim):
        dt = 0.001  # 仿真步长 (0.001秒 即 1000 Hz)
        substeps = 1  # 每次仿真的子步数
        up_axis = 1  # 向上轴线定义 (0是Y轴, 1是Z轴)
     
        class physx(LeggedRobotCfg.sim.physx): # PhysX 物理引擎的底层计算参数
            num_threads = 10      # 物理计算使用的CPU线程数
            solver_type = 1       # 求解器类型 (0: pgs, 1: tgs)
            num_position_iterations = 4 # 位置迭代次数（值越大刚体约束越精确，但不易穿模）
            num_velocity_iterations = 0 # 速度迭代次数
            contact_offset = 0.01  # 接触偏移量 [m]
            rest_offset = 0.0      # 休息时偏移量 [m]
            bounce_threshold_velocity = 0.5  # 发生弹跳反馈的最小相对速度 [m/s]
            max_depenetration_velocity = 1.0 # 最大反穿透速度（防止碰撞解算时机器人被弹飞）
            max_gpu_contact_pairs = 2**23    # GPU接触对最大缓存 (2**24 可支持 8000+ 个环境)
            default_buffer_size_multiplier = 5
            contact_collection = 2 # 接触信息收集模式 (0:不收集, 1:最后一个子步, 2:所有子步)

    # 域随机化（domain_rand类）
    # 实现Sim2Real迁移的关键技术，通过在训练时随机化仿真环境参数，强制策略学习鲁棒性，从而在现实物理世界也能稳定运行。
    class domain_rand(LeggedRobotCfg.domain_rand):
        # 地面摩擦力随机化
        randomize_friction = True
        friction_range = [0.2, 1.3]      # 摩擦系数在 0.2 到 1.3 之间随机
        restitution_range = [0.0, 0.4]   # 地面恢复系数（弹性）随机范围

        # 外部推力干扰（模拟外界撞击）
        push_robots = True
        push_interval_s = 4 # 每隔多少秒推一次机器人
        update_step = 2000 * 24 # 经过这么多次计数后，增加推力持续时间的索引级别
        push_duration = [0, 0.05, 0.1, 0.15, 0.2, 0.25] # 推力的持续时间，随训练增加难度
        max_push_vel_xy = 0.2 # 施加推力后瞬间产生的最大 XY 轴线速度干扰
        max_push_ang_vel = 0.2 # 施加推力后瞬间产生的最大角速度干扰

        # 质量随机化
        randomize_base_mass = True
        added_mass_range = [-3, 3] # 给躯干随机增减质量范围 (-3kg 到 +3kg) 

        # 质心(Center of Mass)随机化
        randomize_com = True
        com_displacement_range = [[-0.05, 0.05], # 质心在 X 轴偏移随机范围 [m]
                                  [-0.05, 0.05], # 质心在 Y 轴偏移随机范围
                                  [-0.05, 0.05]] # 质心在 Z 轴偏移随机范围

        # 电机控制增益(PD参数)随机化
        randomize_gains = True
        stiffness_multiplier_range = [0.8, 1.2]  # Kp 刚度的缩放乘子范围 (±20%)
        damping_multiplier_range = [0.8, 1.2]    # Kd 阻尼的缩放乘子范围 (±20%)

        # 电机输出扭矩随机化
        randomize_torque = True
        torque_multiplier_range = [0.8, 1.2]     # 扭矩输出实际效率的乘子范围

        # 连杆质量随机化
        randomize_link_mass = True
        added_link_mass_range = [0.9, 1.1]       # 各个连杆的质量乘子范围

        # 电机零位偏移随机化（模拟编码器安装误差）
        randomize_motor_offset = True
        motor_offset_range = [-0.035, 0.035] # 施加于电机角度读数上的固定偏差 [弧度]
        
        # 关节摩擦力随机化（模拟电机内部传动摩擦阻力）
        randomize_joint_friction = True
        randomize_joint_friction_each_joint = False
        joint_friction_range = [0.01, 1.15]
        # 下方对每一类独立关节(1-10)分别定义了摩擦力范围
        joint_1_friction_range = [0.01, 1.15]
        joint_2_friction_range = [0.01, 1.15]
        joint_3_friction_range = [0.01, 1.15]
        joint_4_friction_range = [0.5, 1.3]
        joint_5_friction_range = [0.5, 1.3]
        joint_6_friction_range = [0.01, 1.15]
        joint_7_friction_range = [0.01, 1.15]
        joint_8_friction_range = [0.01, 1.15]
        joint_9_friction_range = [0.5, 1.3]
        joint_10_friction_range = [0.5, 1.3]
        
        # 关节阻尼随机化
        randomize_joint_damping = True
        randomize_joint_damping_each_joint = False
        joint_damping_range = [0.3, 1.5]
        # 对不同关节的阻尼单独设置范围...
        joint_1_damping_range = [0.3, 1.5]
        joint_2_damping_range = [0.3, 1.5]
        joint_3_damping_range = [0.3, 1.5]
        joint_4_damping_range = [0.9, 1.5]
        joint_5_damping_range = [0.9, 1.5]
        joint_6_damping_range = [0.3, 1.5]
        joint_7_damping_range = [0.3, 1.5]
        joint_8_damping_range = [0.3, 1.5]
        joint_9_damping_range = [0.9, 1.5]
        joint_10_damping_range = [0.9, 1.5]
        
        # 关节转子惯量随机化
        randomize_joint_armature = True
        randomize_joint_armature_each_joint = False
        joint_armature_range = [0.0001, 0.05]     # 乘子因子
        # 各关节单独的转子惯量配置...
        joint_1_armature_range = [0.0001, 0.05]
        joint_2_armature_range = [0.0001, 0.05]
        joint_3_armature_range = [0.0001, 0.05]
        joint_4_armature_range = [0.0001, 0.05]
        joint_5_armature_range = [0.0001, 0.05]
        joint_6_armature_range = [0.0001, 0.05]
        joint_7_armature_range = [0.0001, 0.05]
        joint_8_armature_range = [0.0001, 0.05]
        joint_9_armature_range = [0.0001, 0.05]
        joint_10_armature_range = [0.0001, 0.05]
        
        # 系统总通信延迟随机化
        add_lag = True
        randomize_lag_timesteps = True
        randomize_lag_timesteps_perstep = False
        lag_timesteps_range = [5, 40]  # 延迟跨越的仿真时间步数范围
        
        # 关节驱动器响应延迟模拟
        add_dof_lag = True
        randomize_dof_lag_timesteps = True
        randomize_dof_lag_timesteps_perstep = False
        dof_lag_timesteps_range = [0, 40]
        
        # 关节位置/速度传感器反馈延迟模拟
        add_dof_pos_vel_lag = False
        randomize_dof_pos_lag_timesteps = False
        randomize_dof_pos_lag_timesteps_perstep = False
        dof_pos_lag_timesteps_range = [7, 25]
        randomize_dof_vel_lag_timesteps = False
        randomize_dof_vel_lag_timesteps_perstep = False
        dof_vel_lag_timesteps_range = [7, 25]
        
        # 机体IMU传感器延迟模拟
        add_imu_lag = False
        randomize_imu_lag_timesteps = True
        randomize_imu_lag_timesteps_perstep = False
        imu_lag_timesteps_range = [1, 10]
        
        randomize_coulomb_friction = True # 开启库仑摩擦力(非线性摩擦)随机化
        joint_coulomb_range = [0.1, 0.9]
        joint_viscous_range = [0.05, 0.1]

    # 指令控制（commands类），定义训练时随机给机器人下达的目标指令
    class commands(LeggedRobotCfg.commands):
        curriculum = True     # 指令课程学习（随训练时长逐步增加指令的目标难度/速度）
        max_curriculum = 1.5  # 最大课程进度倍率
        # 指令维度包含: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (在heading模式下，偏航角速度通过朝向误差计算得出)
        num_commands = 4  
        resampling_time = 25.  # 每隔 25 秒重新采样刷新一次目标指令
        # 训练时期望机器人学习的步态类型列表
        gait = ["walk_omnidirectional","stand","walk_omnidirectional"] 
        # 各步态在其生命周期内的比例时间分配
        gait_time_range = {"walk_sagittal": [2,6],      # 矢状面行走(前后走)
                           "walk_lateral": [2,6],       # 额状面行走(横移)
                           "rotate": [2,3],             # 原地旋转
                           "stand": [2,3],              # 站立不动
                           "walk_omnidirectional": [4,6]} # 全向行走

        heading_command = False  # 是否启用绝对朝向控制。如果为False，则网络直接拟合角速度指令。
        stand_com_threshold = 0.05 # 静止阈值：当期望速度 (vx, vy, yaw).norm 小于此值时，强制机器人转换为静止站立状态
        sw_switch = True # 是否启用上述的站立状态切换逻辑

        # 具体随机采样的目标指令数值范围
        class ranges:
            lin_vel_x = [-0.4, 1.2]     # 目标 X 轴线速度限制范围 [m/s]（前后速度，支持小步倒退和快步前行）
            lin_vel_y = [-0.4, 0.4]     # 目标 Y 轴线速度限制范围 [m/s]（左右横移）
            ang_vel_yaw = [-0.6, 0.6]   # 目标 Z 轴偏航旋转角速度范围 [rad/s]
            heading = [-3.14, 3.14]     # 目标朝向角，覆盖整个圆周 360°

    # 奖励函数设计（rewards类），定义了策略优化的目标和惩罚项
    class rewards:
        # 软限制（Soft Limit）的边界阈值，接近这些边界就会开始惩罚，防止达到绝对物理极限
        soft_dof_pos_limit = 0.98
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.9
        base_height_target = 0.61   # 躯干期望保持的基准高度
        foot_min_dist = 0.2         # 设定的双足间最小距离安全阈值
        foot_max_dist = 1.0         # 设定的双足间最大距离安全阈值

        # final_swing_joint_pos = final_swing_joint_delta_pos + default_pos
        final_swing_joint_delta_pos = [0.25, 0.05, -0.11, 0.35, -0.16, 0.0, -0.25, -0.05, 0.11, 0.35, -0.16, 0.0]
        target_feet_height = 0.03       # 期望足端抬高离地面的距离
        target_feet_height_max = 0.06   # 允许的最大足端抬高距离
        feet_to_ankle_distance = 0.041  # 脚掌到脚踝关节的固定距离
        cycle_time = 0.7                # 定义的步行周期时间 [秒]
        # if true negative total rewards are clipped at zero (avoids early termination problems)
        only_positive_rewards = True    # 开启后，单步奖励的总和如果是负数会被裁剪成 0，防止机器人为了快速结束惩罚而主动自杀（早停）。
        # tracking reward = exp(-error*sigma)
        tracking_sigma = 5              # 速度追踪误差的指数放大系数
        max_contact_force = 700         # 最大接触力限制。地面对脚的反馈力超过 700N 将受到强烈惩罚（减少砸地）。
        
        # 具体的奖励项与其对应的权重系数字典（正为奖励，负为惩罚）
        class scales:
    
            ref_joint_pos = 2.2  # 鼓励关节位置跟随参考位置轨迹
            feet_clearance = 1.  # 鼓励足端在摆动期有良好的离地间隙（防绊倒）
            feet_contact_number = 2.0  # 鼓励足端正确保持接地数量（如单脚站立或双脚站立）
            # gait 步态相关
            feet_air_time = 1.2 # 鼓励足端在空中有足够的腾空时间
            foot_slip = -0.1 # 惩罚脚底在地面的滑移，期望脚踩稳
            feet_distance = 0.2 # 鼓励双足保持适当的间距（防止绊腿）
            knee_distance = 0.2 # 鼓励双膝保持适当间距
            # contact 接触力相关
            feet_contact_forces = -0.01 # 惩罚过大的地面碰撞接触力

            # vel tracking 速度跟踪期望指令的奖励
            tracking_lin_vel = 1.8 # 鼓励机器人跟随 X、Y 的目标线速度
            tracking_ang_vel = 1.1 # 鼓励机器人跟随 Z 轴目标角速度（Yaw）
            vel_mismatch_exp = 0.5  # lin_z; ang x,y (对于指令未要求方向上出现的速度偏移进行惩罚)
            low_speed = 0.2         # 极低速/静止状态下稳定的额外奖励
            track_vel_hard = 0.5    # 速度硬跟踪奖励（严格匹配目标速度）
            # base pos 机体姿态保持
            default_joint_pos = 1.0 # 鼓励所有关节尽量收敛在默认的安全位置附近
            orientation = 1.        # 鼓励机体姿态保持水平稳定（惩罚机身过分倾斜俯仰或横滚）
            feet_rotation = 0.3     # 惩罚脚部发生不必要的多余旋转
            base_height = 0.2       # 奖励机器人维持设定好的躯干高度
            base_acc = 0.2          # 躯干加速度平稳度奖励
            # energy 能量消耗与动作平滑度
            action_smoothness = -0.002 # 惩罚前后两次动作的变化率过大（鼓励动作平滑连贯）
            torques = -8e-9 # 绝对惩罚：惩罚总的关节输出力矩（提倡低能耗）
            dof_vel = -2e-8 # 绝对惩罚：惩罚过快的关节转动速度
            dof_acc = -1e-7 # 绝对惩罚：惩罚过大的关节转动加速度（防震动损伤电机）
            collision = -1. # 强烈惩罚：除脚底外的身体碰撞（如膝盖着地等）
            stand_still = 2.5 # 当接收到站立指令时，如果机器人保持静止且各关节平稳，给予大量奖励
            # limits 极限边界惩罚
            dof_vel_limits = -1. # 惩罚：关节速度超越软限制边界
            dof_pos_limits = -10. # 强烈惩罚：关节角度超越了物理范围软限制边界
            dof_torque_limits = -0.1 # 惩罚：电机力矩到达临界值

    # 归一化配置（normalization类），用于将真实物理单位标准化缩放喂给神经网络
    class normalization:
        class obs_scales:
            # 各类传感器输入网络的缩放系数
            lin_vel = 2.            # 线速度放大倍率
            ang_vel = 1.            # 角速度缩放倍率
            dof_pos = 1.            # 关节角度缩放倍率
            dof_vel = 0.05          # 关节速度缩放倍率
            quat = 1.               # 姿态四元数缩放倍率
            height_measurements = 5.0 # 高度扫描结果放大倍率
        clip_observations = 100. # 将归一化后的观测值严格裁剪在此范围内，防止极端值使网络梯度爆炸
        clip_actions = 100.      # 动作裁剪范围


# PPO（近端策略优化）算法配置参数，包含神经网络架构和训练超参
class X1DHStandCfgPPO(LeggedRobotCfgPPO):
    seed = 5 # 全局随机种子，确保实验可重复
    runner_class_name = 'DHOnPolicyRunner'   # 定义执行环境交互和训练主循环的类名

    # 策略网络和评估网络 (Actor & Critic) 的结构配置
    class policy:
        init_noise_std = 1.0 # PPO初始探索的高斯动作噪声标准差
        actor_hidden_dims = [512, 256, 128]  # Actor(动作生成网络)的MLP隐藏层神经元数量
        critic_hidden_dims = [768, 256, 128] # Critic(价值评估网络)的MLP隐藏层神经元数量
        state_estimator_hidden_dims=[256, 128, 64] # 隐状态/估计器网络的隐藏层参数
        
        # for long_history cnn only (专用于处理长观测历史的CNN参数配置)
        kernel_size=[6, 4]  # 卷积核尺寸
        filter_size=[32, 16] # 卷积输出通道数
        stride_size=[3, 2]   # 卷积步长
        lh_output_dim= 64   # 长历史CNN特征提取后的输出维度
        in_channels = X1DHStandCfg.env.frame_stack # CNN输入的通道数对应历史观测的总帧数

    # 强化学习 PPO 算法超参数配置
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.001   # 策略熵系数（鼓励探索，防止过早收敛至次优解）
        learning_rate = 1e-5   # 网络权重更新的学习率
        num_learning_epochs = 2 # 每次 PPO 更新在一批数据上迭代优化的次数
        gamma = 0.994          # 折扣因子（决定远期奖励在当前状态的重要程度，越接近1眼光越长远）
        lam = 0.9              # GAE (广义优势估计) 的 lambda 参数，平衡方差与偏差
        num_mini_batches = 4   # 将收集到的 batch 切分成 4 个 mini-batch 用于梯度更新
        # 根据是否开启地形高度扫描，动态计算在特权观测向量中，真实线速度(lin_vel)的正确读取位置
        if X1DHStandCfg.terrain.measure_heights:
            lin_vel_idx = (X1DHStandCfg.env.single_num_privileged_obs + X1DHStandCfg.terrain.num_height) * (X1DHStandCfg.env.c_frame_stack - 1) + X1DHStandCfg.env.single_linvel_index
        else:
            lin_vel_idx = X1DHStandCfg.env.single_num_privileged_obs * (X1DHStandCfg.env.c_frame_stack - 1) + X1DHStandCfg.env.single_linvel_index

    # 训练运行器整体流程的配置
    class runner:
        policy_class_name = 'ActorCriticDH' # 策略的具体实现类
        algorithm_class_name = 'DHPPO'      # 算法的具体实现类
        num_steps_per_env = 24  # per iteration (每次迭代网络更新前，每个环境收集的交互步数)
        max_iterations = 20000  # policy最大总更新次数

        # logging 训练记录相关的配置
        save_interval = 100  # 每多少次迭代保存一次模型检查点(checkpoint)
        experiment_name = 'x1_dh_stand' # 实验名称/文件夹名
        run_name = '' 
        # load and resume 加载与续传训练配置
        resume = False   # 是否从旧的存档点恢复训练
        load_run = -1    # -1 代表自动查找并加载最近一次的 run 文件夹
        checkpoint = -1  # -1 代表加载最新生成的 model checkpoint
        resume_path = None  # 续训的具体文件路径，如果为 None 脚本会自动根据上述参数拼接推导