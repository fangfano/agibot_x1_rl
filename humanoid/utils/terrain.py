# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2021 ETH Zurich, Nikita Rudin
# SPDX-FileCopyrightText: Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# ... (此处省略许可证声明文本，保持原样) ...

# Copyright (c) 2024, AgiBot Inc. All rights reserved.


import numpy as np
from numpy.random import choice
from scipy import interpolate

from isaacgym import terrain_utils  # 直接用现成的库，里面包括了SubTerrain类，可以用来定义子地图的内容
from humanoid.envs.base.legged_robot_config import LeggedRobotCfg

# 管理所有子地图模块
class Terrain:
    """
    地形生成核心类。
    用于在 Isaac Gym 中构建高度场 (Heightfield) 或三角网格 (Trimesh) 地图。
    """
    def __init__(self, cfg: LeggedRobotCfg.terrain, num_robots) -> None:

        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type # 地形类型：如 'plane'(纯平地), 'heightfield', 'trimesh'
        if self.type in ["none", 'plane']:
            return  # 如果是纯平地或无地形，直接返回，因为Terrain是用来生成复杂地形的
            
        # 每一个独立子地形块（Sub-terrain）的物理长度和宽度（例如 8米 x 8米）
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        
        # 处理地形生成的概率分布
        # 将配置文件中各地形比例归一化，确保总和为 1
        cfg.terrain_proportions = np.array(cfg.terrain_proportions) / np.sum(cfg.terrain_proportions)
        # 计算累积概率分布（用于后续通过 0~1 的随机数或比例来轮盘赌选择地形类型）
        self.proportions = [np.sum(cfg.terrain_proportions[:i+1]) for i in range(len(cfg.terrain_proportions))]
        
        # 计算子地形块的总数 = 行数 × 列数
        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        # 初始化保存每个机器人出生原点坐标的矩阵
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        
        # platform：给某些地形（如坑、沟壑、楼梯）中心留出的平坦平台尺寸，方便机器人安稳出生
        self.platform = cfg.platform
        
        # 最大难度系数。地形难度与行数(num_rows)挂钩，通常行数越大代表越难。
        # 难度系数归一化到 0 ~ (n-1)/n
        self.max_difficulty = (cfg.num_rows-1)/cfg.num_rows

        # 计算每个子地形块在高度图矩阵中占据的“像素”/“网格”数量 = 物理尺寸 / 水平分辨率
        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale) # 将米单位转为像素单位
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)

        # 整个大地形四周留出的边界尺寸（防止机器人掉进虚空），转化为像素单位
        self.border = int(cfg.border_size/self.cfg.horizontal_scale)
        
        # 计算整个拼接后的总地形矩阵的列数和行数（加上了两侧的边界）
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border

        # 初始化原始高度场矩阵 (用 16位整数表示高度，节省内存)
        self.height_field_raw = np.zeros((self.tot_rows , self.tot_cols), dtype=np.int16)
        # 记录每个网格点对应的地形种类 ID
        self.terrain_type = np.zeros((cfg.num_rows, cfg.num_cols))
        self.idx = 0
        
        # 根据配置决定地形生成模式
        if cfg.curriculum:
            self.curiculum() # 课程学习模式：按难度递增（行）和地形类别（列）规律排列
        elif cfg.selected:
            self.selected_terrain() # 测试模式：强制生成某种指定的单一地形
        else:    
            self.randomized_terrain() # 随机模式：在各个网格里随机撒布地形和难度
              
        # 保存高度样本
        self.heightsamples = self.height_field_raw
        # 如果类型是三角网格(Trimesh)，则调用工具函数将离散的高程图(heightfield)转为顶点和三角面片
        # 通过trimesh创建完全垂直的面，heightfield无法生成完全垂直的面
        if self.type=="trimesh":
            self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(   self.height_field_raw,
                                                                                            self.cfg.horizontal_scale,
                                                                                            self.cfg.vertical_scale,
                                                                                            self.cfg.slope_treshold)
    
    def randomized_terrain(self):
        """ 随机模式：随机生成各地形块的类型和难度，然后拼接到大地图中 """
        for k in range(self.cfg.num_sub_terrains):
            # 将 1D 的索引 k 转换为 2D 的行、列索引 (i, j)
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            # 随机生成地形类型特征值 choice 和难度 difficulty
            choice = np.random.uniform(0, 1) # 从0到1之间随机选择一个值，用于轮盘赌选择地形类型
            difficulty = np.random.choice([0.5, 0.75, 0.9])  # 从3个难度系数中随机抽样，决定了后面生成的地形的难度，比如高度差
            # 调用 make_terrain 生成具体的子块
            terrain = self.make_terrain(choice, difficulty)
            # 将生成的子块覆盖写入到总的高程矩阵的 (i, j) 位置
            self.add_terrain_to_map(terrain, i, j)
        
    def curiculum(self):
        """ 
        课程学习模式：网格具有特定的梯度规律。
        - 每一行 (i) 代表一种难度，越往后越难。
        - 每一列 (j) 代表一种地形类型（按比例分布）。
        """
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                # 难度随着行数 i 线性增加
                difficulty = i / self.cfg.num_rows
                # 类型特征值随列数 j 增加（加上0.001防止越界误差）
                choice = j / self.cfg.num_cols + 0.001

                terrain = self.make_terrain(choice, difficulty)
                self.add_terrain_to_map(terrain, i, j)

    def selected_terrain(self):
        """ 特定地形模式：全地图只生成配置里指定的一种地形 (主要用于调试/展示) """
        terrain_type = self.cfg.terrain_kwargs.pop('type')
        for k in range(self.cfg.num_sub_terrains):
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            # 初始化一个空白的子地形对象
            terrain = terrain_utils.SubTerrain("terrain",
                              width=self.width_per_env_pixels,
                              length=self.width_per_env_pixels,
                              vertical_scale=self.vertical_scale,
                              horizontal_scale=self.horizontal_scale)

            # 动态执行对应的地形生成函数 (如 terrain_utils.pyramid_sloped_terrain)
            eval(terrain_type)(terrain, **self.cfg.terrain_kwargs.terrain_kwargs)
            self.add_terrain_to_map(terrain, i, j)
    
    def make_terrain(self, choice, difficulty):
        """
        核心生成逻辑：根据传入的 类别特征值(choice) 和 难度(difficulty) 创建具体的子地形。
        """
        # 初始化一个平坦的子地形网格
        terrain = terrain_utils.SubTerrain(   "terrain",
                                width=self.width_per_env_pixels,
                                length=self.width_per_env_pixels,
                                vertical_scale=self.cfg.vertical_scale,
                                horizontal_scale=self.cfg.horizontal_scale)
                                
        # 根据 difficulty 动态计算该难度下的几何参数限度
        # 起伏平地的颠簸程度
        rought_flat_min_height = - self.cfg.rough_flat_range[0] - difficulty * (self.cfg.rough_flat_range[1] - self.cfg.rough_flat_range[0]) / self.max_difficulty
        rought_flat_max_height = self.cfg.rough_flat_range[0] + difficulty * (self.cfg.rough_flat_range[1] - self.cfg.rough_flat_range[0]) / self.max_difficulty
        
        # 坡道的坡度
        slope = self.cfg.slope_range[0] + difficulty * (self.cfg.slope_range[1] - self.cfg.slope_range[0]) / self.max_difficulty
        # 崎岖坡道的颠簸程度
        rought_slope_min_height = - self.cfg.rough_slope_range[0] - difficulty * (self.cfg.rough_slope_range[1] - self.cfg.rough_slope_range[0]) / self.max_difficulty
        rought_slope_max_height = self.cfg.rough_slope_range[0] + difficulty * (self.cfg.rough_slope_range[1] - self.cfg.rough_slope_range[0]) / self.max_difficulty
        
        # 台阶的宽度和高度
        stair_width = self.cfg.stair_width_range[0] + difficulty * (self.cfg.stair_width_range[1] - self.cfg.stair_width_range[0]) / self.max_difficulty
        stair_height = self.cfg.stair_height_range[0] + difficulty * (self.cfg.stair_height_range[1] - self.cfg.stair_height_range[0]) / self.max_difficulty
        
        # 离散方块障碍的高度落差
        discrete_obstacles_height = self.cfg.discrete_height_range[0] + difficulty * (self.cfg.discrete_height_range[1] - self.cfg.discrete_height_range[0]) / self.max_difficulty

        # 沟壑的尺寸和深坑的深度
        gap_size = 1. * difficulty
        pit_depth = 1. * difficulty
        amplitude = 0.2 + 0.333 * difficulty
        
        # ======== 轮盘赌选择：比较 choice 落在哪个累积概率区间内 ========
        if choice < self.proportions[0]:
            # 1. 纯平地 (Flat)
            idx = 1
            return terrain
        elif choice < self.proportions[1]:
            # 2. 崎岖平地 (Rough flat)
            idx = 2
            # 创建一个随机的高度乱七八糟的地形
            # 可以通过调整downsampled_scale来让坡度变得平缓或者崎岖不平
            # 通过step在min_height和max_height之间取step个点，然后先下采样（downsampled_scale），再上采样（插值）
            terrain_utils.random_uniform_terrain(terrain, 
                                                 min_height=rought_flat_min_height, 
                                                 max_height=rought_flat_max_height, 
                                                 step=0.005, 
                                                 downsampled_scale=0.2)
        elif choice < self.proportions[3]:
            # 3/4. 崎岖斜坡 (Rough slope) - 分为上坡和下坡
            idx = 4
            if choice < self.proportions[2]:
                idx = 3
                slope *= -1 # 负的坡度即为下坡
            # 先生成金字塔斜坡底子，再在上面加崎岖噪声
            terrain_utils.pyramid_sloped_terrain(terrain, 
                                                 slope=slope, 
                                                 platform_size=self.platform)
            terrain_utils.random_uniform_terrain(terrain, 
                                                 min_height=rought_slope_min_height, 
                                                 max_height=rought_slope_max_height,
                                                 step=0.005, 
                                                 downsampled_scale=0.2)
        elif choice < self.proportions[5]:
            # 5/6. 光滑斜坡 (Slope) - 分为上坡和下坡
            idx = 6
            if choice < self.proportions[4]:
                idx = 5
                slope *= -1
            # 金字塔式的斜坡
            terrain_utils.pyramid_sloped_terrain(terrain, 
                                                 slope=slope, 
                                                 platform_size=self.platform)
        elif choice < self.proportions[7]:
            # 7/8. 楼梯 (Stairs) - 分为上楼梯和下楼梯
            idx = 8
            if choice<self.proportions[6]:
                idx = 7
                stair_height *= -1
            # 金字塔式的楼梯，通过修改stair_height的正负，可以得到上楼梯和下楼梯
            terrain_utils.pyramid_stairs_terrain(terrain, 
                                                 step_width=stair_width, 
                                                 step_height=stair_height, 
                                                 platform_size=self.platform)
        elif choice < self.proportions[8]:
            # 9. 离散障碍方块路 (Discrete) - 类似梅花桩
            idx = 9
            num_rectangles = 20
            rectangle_min_size = 1.
            rectangle_max_size = 2.
            terrain_utils.discrete_obstacles_terrain(terrain, 
                                                     discrete_obstacles_height, 
                                                     rectangle_min_size, 
                                                     rectangle_max_size, 
                                                     num_rectangles, 
                                                     platform_size=self.platform)
        elif choice < self.proportions[9]:
            # 10. 波浪地面 (Wave)
            idx = 10
            terrain_utils.wave_terrain(terrain, 
                                       num_waves=3, 
                                       amplitude=amplitude)
        elif choice < self.proportions[10]:
            # 11. 沟壑地形 (Gap) - 中间断开
            idx = 11
            gap_terrain(terrain, 
                        gap_size=gap_size, 
                        platform_size=self.platform)
        else:
            # 12. 深坑地形 (Pit)
            idx = 12
            pit_terrain(terrain, 
                        depth=pit_depth, 
                        platform_size=self.platform)
        
        self.idx = idx
        return terrain
    
    def add_terrain_to_map(self, terrain, row, col):
        """ 将生成的局部子地形 (terrain) 拷贝拼接到全局高程矩阵 (height_field_raw) 的对应网格位置 """
        i = row
        j = col
        
        # 计算在全局地图中的像素级绝对起止坐标 (考虑到了边界 border)
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        # 覆写高程数据
        self.height_field_raw[start_x: end_x, start_y:end_y] = terrain.height_field_raw

        # 计算这个子地形几何中心在世界坐标系下的物理 XYZ 坐标
        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        
        # 为了保证机器人不在奇形怪状的角落出生，取出地形中心的 2x2 米区域寻找最高点作为其出生 Z 轴高度
        x1 = int((self.env_length/2. - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length/2. + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width/2. - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width/2. + 1) / terrain.horizontal_scale)
        # 去高度值最高的点，不会让生成的机器人穿模，影响训练稳定性
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2])*terrain.vertical_scale
        
        # 记录每个环境对应的出生点原点
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]
        # 记录此网格的地形类别 ID
        self.terrain_type[i, j] = self.idx

# ================= 自定义辅助地形生成函数 =================

def gap_terrain(terrain, gap_size, platform_size=1.):
    """ 生成沟壑地形：将地形中心切掉一块，高度设得很深形成缝隙 """
    # 物理尺寸转换为网格/像素个数
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    
    # 定义中间断层的内外边界
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size
   
    # 将外圈的高度设为负的极大值(-1000) 形成深沟
    terrain.height_field_raw[center_x-x2 : center_x + x2, center_y-y2 : center_y + y2] = -1000
    # 中心保留一个小的高地平台(设为0)供机器人起跳或站立
    terrain.height_field_raw[center_x-x1 : center_x + x1, center_y-y1 : center_y + y1] = 0

def pit_terrain(terrain, depth, platform_size=1.):
    """ 生成深坑地形：在平地中央挖出一个指定深度的方形坑 """
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2) # 计算坑的一半尺寸
    
    # 确定坑的四至范围
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    
    # 挖坑：修改局部高程矩阵的值
    terrain.height_field_raw[x1:x2, y1:y2] = -depth
