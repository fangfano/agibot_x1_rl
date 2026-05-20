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
# 不需要修改的文件 (直接复用)

# 导入配置基类，提供自动实例化嵌套类的功能。
from .base_config import BaseConfig

# 环境配置（机器人、地形、奖励等）
class LeggedRobotCfg(BaseConfig):
    # 环境基本参数
    class env:
        short_frame_stack = 4 # 短期观测帧堆叠数，将前4个时间步的观测数据拼接起来作为当前输入，这能让神经网络推断出速度和加速度等动态信息
        num_envs = 4096 # 并行环境的数量。Isaac Gym 会同时模拟 4096 个机器人
        num_observations = 235 # 机器人每次会“看”到 235 个数值（如身体姿态、关节角度、速度等）
        num_privileged_obs = None # 特权观测维度。如果不为 None，用于非对称训练（Critic 网络可以看到比 Actor 更多、更精确的物理信息，如地面摩擦力）。None 表示不使用。
        num_actions = 12 # 动作空间的维度。对于典型的四足机器人（每条腿3个电机），总共12个动作输出
        env_spacing = 3.  # 每个并行环境之间的物理间隔（3米）。如果使用网格地形，这个参数通常不生效
        send_timeouts = True # 当一个回合（episode）由于时间到了而结束时，是否向算法发送 timeout 信号。这在计算强化学习的奖励期望时很重要（超时算“结束”，而不是“失败死亡”）
        episode_length_s = 20 # 每个回合的最长时间设定为 20 秒
        num_commands = 5 # 速度或方向指令的维度（后面会详细定义这些指令）
        add_stand_bool = False # 是否在观测中增加一个标志位，用于告诉机器人当前处于“站立不动”状态

    class terrain:
        mesh_type = 'trimesh' # 地形的网格渲染类型，这里使用三角网格，这个更好
        horizontal_scale = 0.1 # [m] 地形在水平（X、Y）方向上的分辨率（0.1米/格）  1米 = 10个像素格  
        vertical_scale = 0.005 # [m] 地形在垂直（Z）方向上的高度分辨率     决定地形的精度，只能是这个单位的整数倍
        border_size = 25 # [m] 整个大地图外围留出的平地边界尺寸（25米），防止机器人跑出边界掉下虚空
        curriculum = True # 是否开启地形课程学习。开启后，机器人一开始在简单的平地训练，慢慢移动到台阶、高坡等困难地形
        static_friction = 1.0 # 地面的静摩擦与动摩擦系数
        dynamic_friction = 1.0
        restitution = 0. # 地面的恢复系数（0代表碰撞后完全没有弹性/不反弹）
        # rough terrain only:
        measure_heights = False # 是否开启高度扫描（类似于激光雷达）。如果为True，网络能获取机器人周围的地形高度图
        # robot surrending measure points
        # 定义了以机器人为中心进行高度扫描的相对坐标网格点（这里构建了一个 1m x 1.6m 的扫描网格）。base_points 和 feet_points 则是专门针对底盘和足端周围扫描的坐标点。
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        measured_base_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_base_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        measured_feet_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_feet_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        num_height = len(measured_points_x) * len(measured_points_y) # 计算上述扫描网格点的总数
        selected = False # 是否只强制生成一种特定的地形 select a unique terrain type and pass all arguments
        terrain_kwargs = None # Dict of arguments for selected terrain
        max_init_terrain_level = 5 # 课程学习中，机器人可以初始化的最高地形难度等级（通常0是平地，往上越来越难） starting curriculum state
        terrain_length = 8. # 每一块子地形（模块）的长宽尺寸
        terrain_width = 8.
        num_rows= 10 # 拼接整个大地图的行列数 number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        platform = 3. # 出生地中心纯平地平台的尺寸（3米）
        terrain_dict = {"flat": 0.15,  # 定义各地形的生成概率/比例。比如平地（flat）占0.15，上楼梯（stairs up）占0.35
                        "rough flat": 0.15,
                        "rough slope up": 0.0,
                        "rough slope down": 0.0, 
                        "slope up": 0.,
                        "slope down": 0., 
                        "stairs up": 0.35, 
                        "stairs down": 0.25,
                        "discrete": 0.0, 
                        "wave": 0.0,}
        terrain_proportions = list(terrain_dict.values())

        rough_flat_range = [0.005, 0.02]  # 崎岖平地的随机高度起伏范围
        slope_range = [0, 0.4]   # 斜坡的坡度范围（弧度）
        rough_slope_range = [0.005, 0.02]
        stair_width_range = [0.25, 0.25] 
        stair_height_range = [0.04, 0.1] # 楼梯台阶的高度范围（4到10厘米）
        discrete_height_range = [0.05, 0.25] # 离散跳跃方块地形的随机高度范围
        slope_treshold = 0.75 # 如果生成的坡度超过 0.75 弧度（约43度），物理引擎会将其视作垂直的墙面/断崖进行处理。slopes above this threshold will be corrected to vertical surfaces

    # 外部指令控制配置，控制人类或上层程序发送给机器人的运动指令
    class commands:
        curriculum = True # 开启指令课程学习（先要求机器人慢走，熟练后再要求快跑）
        max_curriculum = 1. # 课程学习的最大难度倍率
        num_commands = 4 # 实际生效的指令维度：X轴线速度、Y轴线速度、偏航角速度、朝向 default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10. # 每隔 10 秒钟，环境会随机给机器人下达一个全新的目标指令 time before command are changed[s]
        heading_command = True # 开启朝向控制。把“保持某个固定角度”转化为对偏航角速度（yaw）的实时调控 if true: compute ang vel command from heading error
        class ranges: # 随机指令的抽样范围
            lin_vel_x = [-1.0, 1.0] # 前后的最大目标线速度在 -1 到 1 m/s 之间 min max [m/s]
            lin_vel_y = [-1.0, 1.0]   # 左右 min max [m/s]
            ang_vel_yaw = [-1, 1]    # 原地旋转的目标角速度范围在 -1 到 1 rad/s min max [rad/s]
            heading = [-3.14, 3.14] # 目标朝向在 -π 到 π 之间（即360度全方位随机）

    # 物理初始状态配置
    class init_state:
        pos = [0.0, 0.0, 1.] # x,y,z [m] 机器人在 X=0, Y=0，高度 Z=1 米 的空中生成（通常利用重力自然掉落到地面）
        rot = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat] 初始姿态的四元数（表示完全水平无倾斜的方向）。
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s] 初始线速度和角速度皆为 0
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = { # 各个电机在没有任何动作输入时的默认打角 target angles when action = 0.0
            "joint_a": 0., 
            "joint_b": 0.}

    # 底层控制器配置
    class control:
        control_type = 'P' # 代表使用纯位置控制。即神经网络输出的是目标位置（通过PD控制器实现） P: position, V: velocity, T: torques
        # PD Drive parameters:
        stiffness = {'joint_a': 10.0, 'joint_b': 15.}  # PD控制中的比例系数 Kp（刚度） [N*m/rad]
        damping = {'joint_a': 1.0, 'joint_b': 1.5}     # PD控制中的微分系数 Kd（阻尼） [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.5 # 动作缩放因子，用于调整神经网络输出的原始动作范围（-1到1）到目标角度范围（-π到π）的缩放比例。default: 0.5
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4 # 控制动作的采样率，即每 4 个时间步长更新一次控制动作。default: 4

    # 机器人资产配置
    class asset:
        file = ""  # 机器人 URDF/MJCF 文件路径
        name = "legged_robot"  # 机器人名称
        foot_name = "None" # 脚部连杆名称（用于索引接触力）
        penalize_contacts_on = []  # 惩罚接触的部位列表
        terminate_after_contacts_on = []  # 接触后终止 episode 的部位列表
        disable_gravity = False  # 是否禁用重力
        collapse_fixed_joints = True  # 是否合并固定关节（提高仿真速度 
        fix_base_link = False # 是否固定基座（ True 表示基座不动，用于调试） 
        default_dof_drive_mode = 3 # 默认驱动模式（0=无，1=位置，2=速度，3=力矩）
        self_collisions = 0 # 自碰撞开关（0=启用，1=禁用，按位掩码）
        replace_cylinder_with_capsule = True # 用胶囊体替换圆柱体（仿真更稳定）
        flip_visual_attachments = True # 是否翻转视觉附件（某些 .obj 网格需要）
        
        # 密度、阻尼、最大速度、转动惯量、碰撞厚度
        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.
        thickness = 0.01

    # 域随机化配置：域随机化用于提高 Sim-to-Real 迁移能力
    class domain_rand:
        randomize_friction = False  # 是否随机化摩擦系数力
        friction_range = [0.2, 1.3]
        restitution_range = [0.0, 0.4]

        push_robots = False # 是否推机器人扰动：每4秒一次，持续0-0.3秒，最大速度0.2m/s，最大角速度0.2rad/s。
        push_interval_s = 4
        update_step = 2000 * 60
        push_duration = [0, 0.1, 0.2, 0.3]
        max_push_vel_xy = 0.2
        max_push_ang_vel = 0.2

        add_ext_force = False # 外力扰动：XY方向最大10N，Z方向5N
        ext_force_max_xy = 10
        ext_force_max_z = 5
        ext_torque_max = 0
        ext_force_interval_s = 10
        add_update_step = 2000 * 60
        add_duration = [0, 0.1, 0.2, 0.3]
        
        continuous_push = False # 持续推力：最大力/力矩0.5，噪声0.5
        max_push_force = 0.5
        max_push_torque = 0.5
        push_force_noise = 0.5
        push_torque_noise = 0.5

        randomize_base_mass = False # 随机化基座质量（±2.5kg）
        added_mass_range = [-2.5, 2.5]

        randomize_com = False # 随机化质心位置（XYZ各±5cm）
        com_displacement_range = [[-0.05, 0.05],
                                  [-0.05, 0.05],
                                  [-0.05, 0.05]]

        randomize_link_com = False # 随机化连杆质心（XYZ各±5mm）
        link_com_displacement_range = [[-0.005, 0.005],
                                  [-0.005, 0.005],
                                  [-0.005, 0.005]]
        
        randomize_base_inertia = False # 随机化基座惯量（98%-102%）
        base_inertial_range = [[0.98,1.02],
                               [0.98,1.02],
                               [0.98,1.02]]
        
        randomize_link_inertia = False # 随机化连杆惯量
        link_inertial_range = [[0.98,1.02],
                               [0.98,1.02],
                               [0.98,1.02]]
        
        randomize_gains = False # 随机化PD增益（刚度和阻尼80%-120%）
        stiffness_multiplier_range = [0.8, 1.2]  # Factor
        damping_multiplier_range = [0.8, 1.2]    # Factor

        randomize_torque = False # 随机化输出力矩（80%-120%）
        torque_multiplier_range = [0.8, 1.2]

        randomize_link_mass = False # 随机化连杆质量（90%-110%）
        added_link_mass_range = [0.9, 1.1]

        randomize_motor_offset = False  # 随机化电机零点偏移（±0.035rad ≈ ±2°）
        motor_offset_range = [-0.035, 0.035] # Offset to add to the motor angles

        randomize_joint_friction = False # 随机化关节摩擦系数力
        randomize_joint_friction_each_joint = False
        joint_friction_range = [0.01, 1.15]   #multiplier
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

        randomize_joint_damping = False # 随机化关节阻尼
        randomize_joint_damping_each_joint = False
        joint_damping_range = [0.3, 1.5]       #multiplier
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
        
        randomize_joint_armature = False # 随机化关节转动惯量
        randomize_joint_armature_each_joint = False
        joint_armature_range = [0.0001, 0.05]     # Factor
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

        add_lag = False # 随机化延迟时间步长（5-70）
        randomize_lag_timesteps = True
        randomize_lag_timesteps_perstep = False
        lag_timesteps_range = [5, 70]
        
        add_dof_lag = False                # 合并配置，这个是接收信号关节位置/速度延迟（0-40步（dof_pos和dof_vel)的延迟,dof_pos 和dof_vel延迟一样
        randomize_dof_lag_timesteps = True
        randomize_dof_lag_timesteps_perstep = False  # 不常用always False
        dof_lag_timesteps_range = [0, 40]
        
        add_dof_pos_vel_lag = False        # 分别配置，这个是接收信号（dof_pos和dof_vel)的延迟,dof_pos 和dof_vel延迟不同
        randomize_dof_pos_lag_timesteps = True
        randomize_dof_pos_lag_timesteps_perstep = False          # 不常用always False
        dof_pos_lag_timesteps_range = [7, 25]
        randomize_dof_vel_lag_timesteps = True
        randomize_dof_vel_lag_timesteps_perstep = False          # 不常用always False
        dof_vel_lag_timesteps_range = [7, 25]
        
        add_imu_lag = False                    # IMU延迟（1-10步
        randomize_imu_lag_timesteps = True
        randomize_imu_lag_timesteps_perstep = False         # 不常用always False
        imu_lag_timesteps_range = [1, 10]
        
        randomize_coulomb_friction = False  # 随机化库仑摩擦和粘性摩擦
        joint_coulomb_range = [0.1, 0.9]
        joint_viscous_range = [0.10, 0.70]
    
    # 奖励函数配置类
    class rewards:
        # 各项奖励权重（负值表示惩罚）：
        # - termination ：终止惩罚
        # - tracking_lin_vel ：线速度跟踪奖励
        # - tracking_ang_vel ：角速度跟踪奖励
        # - lin_vel_z ：垂直速度惩罚
        # - ang_vel_xy ：水平角速度惩罚
        # - orientation ：姿态惩罚
        # - torques ：力矩惩罚（节能）
        # - dof_vel ：关节速度惩罚
        # - dof_acc ：关节加速度惩罚
        # - base_height ：基座高度惩罚
        # - feet_air_time ：脚部腾空时间奖励
        # - collision ：碰撞惩罚
        # - feet_stumble ：脚部绊倒惩罚
        # - action_rate ：动作变化率惩罚（平滑性）
        # - stand_still ：静止站立惩罚
        class scales:
            termination = -0.0
            tracking_lin_vel = 0.
            tracking_ang_vel = 0.
            lin_vel_z = -0.
            ang_vel_xy = -0.0
            orientation = -0.
            torques = -0.0
            dof_vel = -0.
            dof_acc = -0.0
            base_height = -0. 
            feet_air_time =  0.0
            collision = -0.
            feet_stumble = -0.0 
            action_rate = -0.
            stand_still = -0.

        only_positive_rewards = True # 是否只保留正奖励（负总奖励会被截断为0，避免过早终止）
        tracking_sigma = 0.25 # 跟踪奖励的σ参数 tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 1. # 软限制阈值（超过 URDF 限制的比例）
        soft_dof_vel_limit = 1. 
        soft_torque_limit = 1. # 最大接触力（超过此值会被惩罚）
        max_contact_force = 100. # forces above this value are penalized

    # 观测归一化系数（将原始值缩放到合适范围）
    class normalization: 
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        # 观测和动作截断值（防止异常值）
        clip_observations = 100.
        clip_actions = 100.

    # 噪声配置类：增加sim2real的泛化性
    # - dof_pos ：关节位置噪声
    # - dof_vel ：关节速度噪声
    # - lin_vel ：线速度噪声
    # - ang_vel ：角速度噪声
    # - gravity ：重力噪声
    # - height_measurements ：高度测量噪声
    class noise:
        add_noise = True
        noise_level = 1.0  # scales other values
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1

    # viewer camera 相机配置类
    class viewer:
        ref_env = 0
        pos = [10, 0, 6]  # [m]  相机位置
        lookat = [11., 5, 3.]  # [m]  观测点

    # ### 仿真配置
    class sim:
        dt =  0.005  # 仿真时间步长（0.005s = 200Hz）
        substeps = 1  # 每个仿真时间步长的子步数
        gravity = [0., 0. ,-9.81]  # [m/s^2]  重力加速度
        up_axis = 1  # 0 is y, 1 is z  这里有两轴坐标系摆放方向

        class physx:
            num_threads = 10  # 物理仿真线程数
            solver_type = 1  # 求解器类型  0: pgs, 1: tgs
            num_position_iterations = 4 # 位置和速度求解器迭代次数
            num_velocity_iterations = 0
            contact_offset = 0.01  # [m] # 接触检测偏移和静止偏移
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.5 # 0.5 [m/s] # 弹跳阈值速度（低于此值不弹跳）
            max_depenetration_velocity = 1.0 # 最大穿透恢复速度
            max_gpu_contact_pairs = 2**23 # 最大 GPU 接触对数（800万+） 2**24 -> needed for 8000 envs and more 
            default_buffer_size_multiplier = 5 # 缓冲区大小倍数
            contact_collection = 2 # 接触收集模式（0=不收集，1=最后子步，2=所有子步） 0: never, 1: last sub-step, 2: all sub-steps (default=2)

# PPO 算法配置
class LeggedRobotCfgPPO(BaseConfig):
    seed = 1
    runner_class_name = 'OnPolicyRunner'
    # 策略网络：初始噪声标准差，Actor/Critic隐藏层维度
    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]

    class algorithm:
        # training params
        value_loss_coef = 1.0 # 价值损失系数
        use_clipped_value_loss = True  # 是否使用裁剪价值损失
        clip_param = 0.2 # PPO clip 参数（限制策略更新幅度）
        entropy_coef = 0.01 # 熵系数（控制探索度） 0.01 = 1000
        num_learning_epochs = 5 # 每次学习迭代的轮数
        num_mini_batches = 4 # 小批量数量（批量大小 = num_envs × nsteps / nminibatches）
        learning_rate = 1.e-3 #5.e-4
        schedule = 'adaptive' # 学习率调度（ 'adaptive' =自适应， 'fixed' =固定）
        gamma = 0.99 # 折扣因子（未来奖励的权重）
        lam = 0.95 # GAE λ 参数（广义优势估计）
        desired_kl = 0.01 # 期望 KL 散度（用于自适应学习率）
        max_grad_norm = 1. # 最大梯度范数（用于裁剪梯度）

    class runner:
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24 # 每个环境每轮步数 per iteration 
        max_iterations = 1500 # 最大迭代次数（策略更新次数） number of policy updates

        # logging
        save_interval = 100 # 保存间隔（每100次迭代检查保存） check for potential saves every this many iterations
        experiment_name = 'test'
        run_name = ''
        # 恢复训练参数（是否继续训练、加载哪个运行/检查点）
        resume = False
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt