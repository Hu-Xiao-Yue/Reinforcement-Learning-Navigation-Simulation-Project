from contextlib import closing
from io import StringIO
from os import path
from typing import Any, List, Tuple, Optional, Dict
import random

import numpy as np
import pygame

import gymnasium as gym
from gymnasium import Env, spaces
from gymnasium.envs.toy_text.utils import categorical_sample
from gymnasium.error import DependencyNotInstalled

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

POSITION_MAPPING = {UP: [-1, 0], RIGHT: [0, 1], DOWN: [1, 0], LEFT: [0, -1]}
OPPOSITE_DIRECTION = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}

PLAYER = 0
START_POINT = 1
END_POINT = 2
BUTTON = 3
BRIDGE = 4
CLIFF = 5
ENEMY_THIS = 6
ENEMY_OTHERS= 7

OBJECTS = [PLAYER, START_POINT, END_POINT, BUTTON, BRIDGE, CLIFF , ENEMY_THIS , ENEMY_OTHERS]


class Enemy:
    """自动移动的敌人类"""
    #创建敌人的类，敌人会自己移动，初始化时需要传入 敌人初始位置、地图形态、悬崖位置
    def __init__(self, position: Tuple[int, int], shape: Tuple[int, int], move_interval: int = 1):
        self.position = np.array(position)
        self.shape = shape
        self.direction = random.choice([UP, DOWN, LEFT, RIGHT])  #控制下一步enmey准备尝试的方向
        self.move_counter = 0
        self.move_interval = move_interval  #控制敌人移动速度（一步一动）
        self.image_index = self.direction
        self.reward = 0 

    def _change_direction(self):
        """随机更改方向，不出界即可"""
        directions = [UP, DOWN, LEFT, RIGHT]
        random.shuffle(directions)
        for d in directions:
            test_pos = self.position + np.array(POSITION_MAPPING[d])
            if self._is_valid_position(test_pos):
                self.direction = d
                break
        else:
            self.direction = OPPOSITE_DIRECTION[self.direction]  # 强制调头
    
    def move(self, cliff_mask, bridge_mask, agent_action: int = None) -> np.ndarray:
        """执行移动逻辑"""
        self.move_counter += 1
        if self.move_counter < self.move_interval:  
            return self.position.copy()  

        self.move_counter = 0
        if agent_action is not None:
            self.direction = agent_action
        next_pos = self.position + np.array(POSITION_MAPPING[self.direction])

        if self._is_cliff_without_bridge(next_pos, cliff_mask, bridge_mask):
            self.reward -= 10 
            if agent_action is None:
                self._change_direction()  # 没有更新位置，仅更换方向用于下一步移动          
        elif not self._is_valid_position(next_pos):
            if agent_action is None:                
                self._change_direction()    
        else:
            self.position = next_pos
        
        self.image_index = self.direction
        return self.position.copy()

    def _is_valid_position(self, pos: np.ndarray) -> bool:
        """检查位置是否有效"""
        row, col = pos
        if row < 0 or row >= self.shape[0] or col < 0 or col >= self.shape[1]:
            return False
        if (row, col) == (self.shape[0] - 1, self.shape[1] - 1):  
            return False
        return True
        
    def _is_cliff_without_bridge(self, pos: np.ndarray, cliff_mask, bridge_mask) -> bool:
        """检查下一步位置是否是「无桥的悬崖」"""
        row, col = pos
        # 先检查是否越界
        if row < 0 or row >= self.shape[0] or col < 0 or col >= self.shape[1]:
            return False
        # 是悬崖 且 不是桥 → 返回True
        return cliff_mask[row, col] and not bridge_mask[row, col]

    def get_position_tuple(self) -> Tuple[int, int]: 
        return tuple(self.position)   
    
    def reset_reward(self):
        """重置奖励"""
        self.reward = 0


class CliffWalkingEnv(Env):
    """CliffWalking 环境"""

    metadata = {
        "render_modes": ["human", "rgb_array", "ansi"],
        "render_fps": 3,
    }

    def __init__(self, render_mode = "human", level: int = 1,
                 dynamic_cliff_interval: int = 5, enemy_observation: int = 1, train: bool=False):
        self.shape = (11, 8)
        self.observation_layers = len(OBJECTS)
        self.start_state_index = np.ravel_multi_index((0, 0), self.shape) 
        self.s = self.start_state_index
        self.nS = np.prod(self.shape)
        self.nA = 4
        self.bridge = [False, False]
        self.current_distance_vertical = self.shape[0]-1       
             
        self.player_reward = 0  #玩家累计奖励（仅用于窗口可视化）
        self.current_player_reward = 0  #当前步的即时奖励
        self.max_steps = 1000  

        self.enemies = []    
        self.enemy_observation = enemy_observation  #传入需要观测的enemy  
        
        self.level = level
        self.dynamic_cliff_interval = dynamic_cliff_interval 
        self.step_count = 0            #玩家移动步数，计数
        self.dynamic_cliff_count = 0   #动态悬崖更新，计数
        self.train = train       

        self._init_cliff()   
        self._init_button()  
        self._init_bridge()  
        self._init_dynamic_cliff()  
        self._update_dynamic_cliff()  
    
        # Level 4: Enemy List
        if self.level == 4:  
            self._init_enemies()
        self.enemy_action = []
        self.current_enemy_reward = []
        
        # 观测空间输出矩阵
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,  #One-hot编码形式
            shape=(len(OBJECTS), self.shape[0], self.shape[1]),
            dtype=np.float32
        )  
        self.action_space = gym.spaces.Discrete(self.nA)  #discrete表示有限整数子集

        self.render_mode = render_mode

        # pygame 资源
        self.cell_size = (60, 60) 
        self.window_size = (
            self.shape[1] * self.cell_size[1],
            self.shape[0] * self.cell_size[0],
        )

        # 初始化资源变量
        self.window_surface = None
        self.clock = None
        self.elf_images = None
        self.enemy_imgs = None
        self.start_img = None
        self.goal_img = None
        self.cliff_img = None
        self.mountain_bg_img = None
        self.near_cliff_img = None
        self.gate_img = None
        self.bridge_imgs = None
        self.button_imgs = None
        self.mountain_bg_disappear_img = None
        self.near_cliff_disappear_img = None
        self.cliff_near_dynamic_cliff_img = None
        self.reward_imgs = None

    def _init_cliff(self):
        """初始化悬崖"""
        self._cliff = np.zeros(self.shape, dtype=np.float32)
        self._cliff[3, :] = 1.0
        self._cliff[7, :] = 1.0

        if self.level == 1:
            self._cliff = np.zeros(self.shape, dtype=np.float32)
            self._cliff[3, 0:-3] = 1.0
            self._cliff[7, 3:] = 1.0

    def _init_dynamic_cliff(self):
        """清空上一轮的动态悬崖"""
        self._dynamic = np.zeros(self.shape, dtype=np.float32)  

    def _init_bridge(self, step=0):
        """初始化桥梁"""
        positions = [(0, 3), (4, 7)] 
        if step == 0:
            self._bridge = np.zeros(self.shape, dtype=np.float32)
        elif step == 1:
            for pos in positions:    
                col = random.randint(*pos)  
                while self._dynamic[2, col] or self._dynamic[4, col]:  
                    col = random.randint(*pos)
                self._bridge[3, col] = 1.0   #在第3行修桥
        else:
            for pos in positions:
                col = random.randint(*pos)
                while self._dynamic[6, col] or self._dynamic[8, col]:
                    col = random.randint(*pos)
                self._bridge[7, col] = 1.0  #在第7行修桥

    def _init_button(self):
        """初始化按钮"""
        self._button = np.zeros(self.shape, dtype=np.float32)
        if self.level > 1:
            # 第一个按钮在上半区
            row = random.randint(0, 1)
            col = random.randint(5, 7)
            self._button[row, col] = 1.0

            # 第二个按钮在下半区
            row = random.randint(4, 5)
            col = random.randint(5, 7)
            self._button[row, col] = 1.0

    def _init_enemies(self):
        """初始化第四关的敌人"""
        safe_positions = [(0, 5), (6, 3)] 
        for pos in safe_positions:       
                  
            self.enemies.append(Enemy(pos, self.shape)) 
            self.enemy_action = [0] * len(self.enemies)
            self.current_enemy_reward = [0] * len(self.enemies)

    def _init_pygame_resources(self):
        """初始化pygame资源"""
        if self.window_surface is None:  
            pygame.init()
            if self.render_mode == "human":  
                pygame.display.init()
                pygame.display.set_caption(f"Cliff Walking")
                self.window_surface = pygame.display.set_mode(self.window_size)
            else:
                self.window_surface = pygame.Surface(self.window_size)

        if self.clock is None:
            self.clock = pygame.time.Clock()

        # 加载玩家图片
        if self.elf_images is None:
            hikers = [
                path.join(path.dirname(__file__), "img/elf_up.png"),
                path.join(path.dirname(__file__), "img/elf_right.png"),
                path.join(path.dirname(__file__), "img/elf_down.png"),
                path.join(path.dirname(__file__), "img/elf_left.png"),
            ]
            self.elf_images = [
                pygame.transform.scale(pygame.image.load(f_name), self.cell_size)
                for f_name in hikers
            ]

        # 加载敌人图片
        if self.enemy_imgs is None and self.level >= 4:  
            enemy_imgs = [
                path.join(path.dirname(__file__), "img/enemy_up.png"),
                path.join(path.dirname(__file__), "img/enemy_right.png"),
                path.join(path.dirname(__file__), "img/enemy_down.png"),
                path.join(path.dirname(__file__), "img/enemy_left.png"),
            ]
            self.enemy_imgs = [
                pygame.transform.scale(pygame.image.load(f_name), (40, 40))  
                for f_name in enemy_imgs
            ]

        # 加载其他资源
        if self.start_img is None:
            file_name = path.join(path.dirname(__file__), "img/stool.png")
            self.start_img = pygame.transform.scale(
                pygame.image.load(file_name), self.cell_size
            )
        if self.goal_img is None:
            file_name = path.join(path.dirname(__file__), "img/cookie.png")
            self.goal_img = pygame.transform.scale(
                pygame.image.load(file_name), self.cell_size
            )
        if self.mountain_bg_img is None:
            bg_imgs = [
                path.join(path.dirname(__file__), "img/mountain_bg1.png"),
                path.join(path.dirname(__file__), "img/mountain_bg2.png"),
            ]
            self.mountain_bg_img = [
                pygame.transform.scale(pygame.image.load(f_name), self.cell_size)
                for f_name in bg_imgs
            ]
        if self.near_cliff_img is None:
            near_cliff_imgs = [
                path.join(path.dirname(__file__), "img/mountain_near-cliff1.png"),
                path.join(path.dirname(__file__), "img/mountain_near-cliff2.png"),
            ]
            self.near_cliff_img = [
                pygame.transform.scale(pygame.image.load(f_name), self.cell_size)
                for f_name in near_cliff_imgs
            ]
        if self.cliff_img is None:
            file_name = path.join(path.dirname(__file__), "img/mountain_cliff.png")
            self.cliff_img = pygame.transform.scale(
                pygame.image.load(file_name), self.cell_size
            )
        if self.cliff_near_dynamic_cliff_img is None:
            file_name = path.join(path.dirname(__file__), "img/mountain_near_cliff.png")
            self.cliff_near_dynamic_cliff_img = pygame.transform.scale(
                pygame.image.load(file_name), self.cell_size
            )
        if self.gate_img is None:
            file_name = path.join(path.dirname(__file__), "img/gate.png")
            self.gate_img = pygame.transform.scale(
                pygame.image.load(file_name), 
                (self.cell_size[0] // 2, self.cell_size[1] // 2)
            )
        if self.bridge_imgs is None:
            file_name = path.join(path.dirname(__file__), "img/bridge.png")
            self.bridge_imgs = pygame.transform.scale(
                pygame.image.load(file_name),
                (self.cell_size[0] - 10, self.cell_size[1] + 17)
                )
        if self.button_imgs is None:
            button_imgs = [
                path.join(path.dirname(__file__), "img/button_off.png"),
                path.join(path.dirname(__file__), "img/button_on.png"),
            ]
            self.button_imgs = [
                pygame.transform.scale(
                    pygame.image.load(f_name), 
                    (self.cell_size[0] - 10, self.cell_size[1] - 10))
                for f_name in button_imgs
            ]

        if self.mountain_bg_disappear_img is None:
            bg_imgs = [
                path.join(path.dirname(__file__), "img/mountain_bg1_disappear.png"),
                path.join(path.dirname(__file__), "img/mountain_bg2_disappear.png"),
            ]
            self.mountain_bg_disappear_img = [
                pygame.transform.scale(pygame.image.load(f_name), self.cell_size)
                for f_name in bg_imgs
            ]

        if self.near_cliff_disappear_img is None:
            near_cliff_imgs = [
                path.join(path.dirname(__file__), "img/mountain_near-cliff1_disappear.png"),
                path.join(path.dirname(__file__), "img/mountain_near-cliff2_disappear.png"),
            ]
            self.near_cliff_disappear_img = [
                pygame.transform.scale(pygame.image.load(f_name), self.cell_size)
                for f_name in near_cliff_imgs
            ]

    def _update_dynamic_cliff(self):  
        """Level 3: 更新动态cliff地形"""
        if self.level < 3:
            return
               
        if self.dynamic_cliff_count % self.dynamic_cliff_interval != 0:  
            return
        
        self._init_dynamic_cliff()
            
        ranges = [((0, 2), (0, 3)), ((0, 2), (4, 7)),
                    ((4, 6), (0, 3)), ((4, 6), (4, 7)),
                    ((8, 10), (0, 3)), ((8, 10), (4, 7))]  

        player_row, player_col = np.unravel_index(self.s, self.shape)

        for row_range, col_range in ranges:
            max_attempts = 50
            attempts = 0
            while attempts < max_attempts:
                row = random.randint(*row_range)
                col = random.randint(*col_range) 

                bridge_above = self._bridge[min(row + 1, self.shape[0]-1), col]
                bridge_below = self._bridge[max(row - 1, 0), col]             
                is_button = self._button[row, col]                     #判断按钮
                is_player = (row == player_row and col == player_col)  #判断玩家
                is_point = (row == 0 and col == 0) or (row == self.shape[0]-1 and col == self.shape[1]-1)   #判断起终点
                
                is_enemy = False
                if self.enemies:
                    for enemy in self.enemies:
                        enemy_row, enemy_col = enemy.get_position_tuple()
                        if enemy_row == row and enemy_col == col: 
                            is_enemy =True 
                            break                                      #判断敌人

                if not bridge_above and not bridge_below and not is_button and not is_player and not is_point and not is_enemy:                     
                    self._dynamic[row, col] = True   #无重合，则生成一个动态悬崖
                    break
                attempts += 1
          
    def _limit_coordinates(self, coord: np.ndarray) -> np.ndarray:
        """防止agent移出网格"""
        coord[0] = np.clip(coord[0], 0, self.shape[0] - 1)  #clip-限制数字在一个指定的范围
        coord[1] = np.clip(coord[1], 0, self.shape[1] - 1)
        return coord

    def _check_enemy_collision(self, player_position: Tuple[int, int]) -> bool:
        """检查是否与敌人碰撞"""
        if self.level != 4:
            return False            
        for enemy in self.enemies:            
            if enemy.get_position_tuple() == player_position:
                return True 
        return False

    def _make_reward_list(self):
        return [float(self.current_player_reward)] + list(self.current_enemy_reward)
    
    def step(self, player_action: int, enemy_action: list[int] = None):
        """执行一步动作，并根据下一步的状态计算奖励"""
        self.step_count += 1
        if self.level > 2:
            self.dynamic_cliff_count += 1
        info = {"level": self.level, "step": self.step_count}

        # 重置当前步奖励
        self.current_player_reward = 0

        # 步数惩罚
        self.current_player_reward -= 1
        info["result"] = "continue"

        # 执行动作
        delta = POSITION_MAPPING[int(player_action)]
        current_pos = np.array(np.unravel_index(self.s, self.shape))  
        new_position = current_pos + np.array(delta)  
        new_position = self._limit_coordinates(new_position).astype(int)

        s_new = np.ravel_multi_index(tuple(new_position), self.shape) 
        self.s = s_new
        self.lastaction = player_action
        row, col = np.unravel_index(self.s, self.shape)
        player_pos = (row, col)

        # 检查是否达到最大步数，被动中断游戏
        truncated = self.step_count >= self.max_steps 

        # Level 3: 更新动态地形
        self._update_dynamic_cliff()

        # 检查是否向下移动，奖励+10
        if self.shape[0] - 1 - row < self.current_distance_vertical: 
            self.current_player_reward += 10
            self.current_distance_vertical = self.shape[0] - 1 - row
        
        # 检查是否原地不动（即撞墙），奖励-10
        if current_pos[0] == new_position[0] and current_pos[1] == new_position[1]: 
            self.current_player_reward -= 10 

        # 检查是否按到按钮，按到则显示桥梁，奖励+100
        if self._button[row, col] and self.level > 1:
            if 0 <= row <= 3 and not self.bridge[0]:
                self.bridge[0] = True
                self._init_bridge(step=1)
                self.current_player_reward += 100
            elif 4 <= row <= 7 and not self.bridge[1]:
                self.bridge[1] = True
                self._init_bridge(step=2)
                self.current_player_reward += 100
    
        # 检查是否掉入悬崖，奖励-100
        # 基础悬崖
        if self._cliff[player_pos]:
            if not self._bridge[player_pos]:
                self.current_player_reward -= 100         
                info["result"] = "drop"

                if self.train == False:
                    self.player_reward += self.current_player_reward 
                    self.reset(keep_rewards=True)
                else:
                    self.reset(keep_rewards=False)       
                observation = self.generate_observation()
                return observation, self._make_reward_list(), False, False, info
                
        # 动态悬崖
        if self._dynamic[player_pos]:
            self.current_player_reward -= 100
            info["result"] = "drop"

            if self.train == False:
                self.player_reward += self.current_player_reward 
                self.reset(keep_rewards=True)
            else:
                self.reset(keep_rewards=False)          
            observation = self.generate_observation()
            return observation, self._make_reward_list(), False, False, info
                
        # Level 4: 敌人移动并计算奖励
        if self.level == 4:
            if self._check_enemy_collision(player_pos):
                self.current_player_reward -= 150
                for i, enemy in enumerate(self.enemies):
                    if enemy.get_position_tuple() == player_pos:
                        enemy.reward += 50
                        self.current_enemy_reward[i] = 50

                if self.train == False:
                    self.player_reward += self.current_player_reward 
                    self.reset(keep_rewards=True)
                else:
                    self.reset(keep_rewards=False)           
                observation = self.generate_observation()
                return observation, self._make_reward_list(), False, False, info
            
            all_cliff = self._cliff + self._dynamic 
            for i, enemy in enumerate(self.enemies):               
                if enemy_action is not None:  #enemy接入模型控制
                    self.enemy_action[i] = enemy_action[i]
                    enemy.move(all_cliff, self._bridge, agent_action=self.enemy_action[i])
                else:
                    self.enemy_action[i] = enemy.direction  #direction表示下一步要采取的动作，所以在move之前
                    enemy.move(all_cliff, self._bridge)
 
                # 玩家与敌人相撞
                if self._check_enemy_collision(player_pos):
                    self.current_player_reward -= 150
                    for j,e in enumerate(self.enemies):
                        if e.get_position_tuple() == player_pos:
                            e.reward += 50
                            self.current_enemy_reward[j] = 50

                    if self.train == False:
                        self.player_reward += self.current_player_reward 
                        self.reset(keep_rewards=True)
                    else:
                        self.reset(keep_rewards=False)           
                    observation = self.generate_observation()
                    return observation, self._make_reward_list(), False, False, info
                               
        # 检查是否到达终点，主动中断游戏，奖励+200
        terminal_state = (self.shape[0] - 1, self.shape[1] - 1)
        terminated = tuple(new_position) == terminal_state
        if terminated:
            self.current_player_reward += 200
            info["result"] = "goal"  
            if self.train:
                self.reset(keep_rewards=False) 
                observation = self.generate_observation()
                return observation, self._make_reward_list(), terminated, truncated, info
            else:
                if self.level < 4:                   
                    self.next_level()   # 自动进入下一关    
                    # print("GO to Level %d"%(self.level))               
                    terminated = False  # 重置终止标志，继续游戏
                else:
                    self.level = 1        # 重启游戏进入第一关
                    # print("GO to Level %d"%(self.level))
                    self.step_count = 0   # 重新开始步数计数
                    self.reset(keep_rewards=False) 
                    observation = self.generate_observation()
                    return observation, self._make_reward_list(), terminated, truncated, info

        # 更新累计奖励（self.player_reward仅用于窗口可视化）
        self.player_reward += self.current_player_reward 

        # 渲染
        if self.render_mode == "human":
            self.render()
               
        # 返回离散状态           
        observation = self.generate_observation()
        return observation, self._make_reward_list(), terminated, truncated, info

    def generate_observation(self):
        """生成矩阵观测（用于某些需要）"""
        # 全局观测 OBJECTS = [PLAYER, START_POINT, END_POINT, BUTTON, BRIDGE, CLIFF , ENEMY_THIS , ENEMY_OTHERS]
        observation = np.zeros((len(OBJECTS), self.shape[0], self.shape[1]), dtype=np.float32) #三维8*11*8 
        
        ## add first layer for player
        row, col = np.unravel_index(self.s, self.shape) 
        observation[PLAYER, row, col] = 1.0

        ## add start point and end point
        observation[START_POINT,0, 0] = 1.0
        observation[END_POINT, -1, -1] = 1.0

        ## add BUTTON
        observation[BUTTON,:,:] = self._button[:,:]   

        ## add BRIDGE
        observation[BRIDGE, :, :] = self._bridge[:, :]

        ## add CLIFF
        observation[CLIFF, :, :] = self._cliff[:, :] + self._dynamic[:, :]
        
        ## add ENEMY
        for i, enemy in enumerate(self.enemies):       
            enemy_row, enemy_col = enemy.get_position_tuple()
            directions = [(0,0), (-1,0), (1,0), (0,-1), (0,1)]
            for r, c in directions:             
                e_row = enemy_row + r
                e_col = enemy_col + c
                if 0 <= e_row < self.shape[0] and 0 <= e_col < self.shape[1]:
                    observation[ENEMY_THIS, e_row, e_col] = 1.0


        # 创建敌人的独立观测
        obs_list = []
        for i in range(len(self.enemies)):
            temp = np.zeros((len(OBJECTS), self.shape[0], self.shape[1]), dtype=np.float32)
           
            row, col = np.unravel_index(self.s, self.shape) 
            temp[PLAYER, row, col] = 1.0            
            temp[START_POINT, 0, 0] = 1.0
            temp[END_POINT, -1, -1] = 1.0      
            temp[BUTTON, :, :] = self._button[:,:]             
            temp[BRIDGE, :, :] = self._bridge[:, :]
            temp[CLIFF, :, :] = self._cliff[:, :] + self._dynamic[:, :]
            obs_list.append(temp)

        for j, enemy in enumerate(self.enemies):       
            enemy_row, enemy_col = enemy.get_position_tuple()
            directions = [(0,0), (-1,0), (1,0), (0,-1), (0,1)]
            for r, c in directions:     
                e_row = enemy_row + r
                e_col = enemy_col + c
                if 0 <= e_row < self.shape[0] and 0 <= e_col < self.shape[1]:
                    if j == self.enemy_observation:    #判断该enemy是否是被观测的enemy
                        obs_list[j][ENEMY_THIS, e_row, e_col] = 1.0
                    else:
                        obs_list[j][ENEMY_OTHERS, e_row, e_col] = 1.0                       
        return [observation, *obs_list]
    
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None,
              keep_rewards: bool = False):
        """在 进入下一关/遇到敌人/掉入悬崖 时重置环境"""
        super().reset(seed=seed)
        
        self.s = 0
        self.lastaction = None
        if self.train:
            self.step_count = 0  #总步数清零
        self.dynamic_cliff_count = 0  #动态悬崖计数器清零
        self.current_distance_vertical = self.shape[0] - 1

        if not keep_rewards:
            self.player_reward = 0

        self._init_cliff()
        self.bridge = [False, False]
        self._init_button()
        self._init_bridge()
        self._init_dynamic_cliff()
        self._update_dynamic_cliff()

        # Level 4
        if self.level == 4:
            self.enemies.clear()
            self._init_enemies()
            for enemy in self.enemies:
                enemy.reset_reward()

        if self.render_mode == "human":
            self.render()

        observation = self.generate_observation()
        return observation, {"prob": 1, "level": self.level}

    def render(self):
        """渲染环境"""
        if self.render_mode == "ansi":
            return self._render_text()
        else:
            return self._render_gui(self.render_mode)

    def _render_gui(self, mode):
        """GUI渲染"""
        self._init_pygame_resources()

        self.window_surface.fill((0, 0, 0))

        # 渲染背景
        for s in range(self.nS):
            row, col = np.unravel_index(s, self.shape)
            pos = (col * self.cell_size[0], row * self.cell_size[1])

            ## render game board
            check_board_mask = row % 2 ^ col % 2
            self.window_surface.blit(self.mountain_bg_img[check_board_mask], pos)
            
            # render dynamic cliff
            if self._dynamic[row, col]:
                # 判断：第四关 + 动态悬崖下一格是固定悬崖 + 下一格不越界
                if row > 0 and self._cliff[row - 1, col]:
                    self.window_surface.blit(self.cliff_near_dynamic_cliff_img, pos)
                else:
                    self.window_surface.blit(self.cliff_img, pos)
          
            # render cliff
            if self._cliff[row, col]:
                if row > 0 and self._dynamic[row - 1, col]:
                    self.window_surface.blit(self.cliff_near_dynamic_cliff_img, pos)
                else:
                    self.window_surface.blit(self.cliff_img, pos)

            ## change mountain to near cliff mountain
            if row < self.shape[0] - 1 and self._cliff[row + 1, col] and not self._dynamic[row, col]:
                self.window_surface.blit(self.near_cliff_img[check_board_mask], pos)

            # render button
            if self.level >= 2:
                if self._button[row, col]:
                    if 0 <= row <= 2:
                        if self.bridge[0]:
                            self.window_surface.blit(self.button_imgs[1], (pos[0] + 5, pos[1] - 10))
                        else:
                            self.window_surface.blit(self.button_imgs[0], (pos[0] + 5, pos[1] - 10))
                    else:
                        if self.bridge[1]:
                            self.window_surface.blit(self.button_imgs[1], (pos[0] + 5, pos[1] - 10))
                        else:
                            self.window_surface.blit(self.button_imgs[0], (pos[0] + 5, pos[1] - 10))

            ## 渲染桥梁
            if self.level >= 2 and self.bridge:
                if self._bridge[row, col]:
                    self.window_surface.blit(self.bridge_imgs, (pos[0] + 5, pos[1] - 15))

            # 渲染起点和终点
            if s == self.start_state_index:
                self.window_surface.blit(self.start_img, pos)
            if s == self.nS - 1:
                if self.level != 4:
                    self.window_surface.blit(self.gate_img, (pos[0] + 15, pos[1] + 15))
                else:
                    self.window_surface.blit(self.goal_img, pos)

            # 渲染Level 4的敌人
            if self.level >= 4:
                for enemy in self.enemies:
                    if enemy.get_position_tuple() == (row, col):
                        elf_pos = (pos[0], pos[1] - 0.1 * self.cell_size[1])
                        self.window_surface.blit(self.enemy_imgs[enemy.image_index], (elf_pos[0] + 10, elf_pos[1] + 10))

            # 渲染玩家
            if s == self.s:
                elf_pos = (pos[0], pos[1] - 0.1 * self.cell_size[1])
                last_action = self.lastaction if self.lastaction is not None else 2
                self.window_surface.blit(self.elf_images[last_action], elf_pos)

        # 显示关卡信息
        font = pygame.font.Font(None, 36)
        level_text = font.render(f"Level: {self.level}", True, (255, 255, 255))
        self.window_surface.blit(level_text, (370, 10))
        font = pygame.font.Font(None, 25)
        reward_text = font.render(f"Reward: {self.player_reward}", True, (255, 255, 255))
        self.window_surface.blit(reward_text, (370, 40))

        # 显示步数
        step_text = font.render(f"Step: {self.step_count}", True, (255, 255, 255))
        self.window_surface.blit(step_text, (370, 70))

        if mode == "human":
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.window_surface)), axes=(1, 0, 2)
            )

    def _render_text(self):
        """文本渲染"""
        outfile = StringIO()
        for s in range(self.nS):
            position = np.unravel_index(s, self.shape)
            if self.s == s:
                output = " P "
            elif position == (self.shape[0] - 1, self.shape[1] - 1):
                output = " G "
            elif self._cliff[position]:
                output = " C "
            elif self.level == 4 and self._check_enemy_collision(position):
                output = " E "
            else:
                output = " . "

            if position[1] == 0:
                output = output.lstrip()
            if position[1] == self.shape[1] - 1:
                output = output.rstrip()
                output += "\n"
            outfile.write(output)

        outfile.write(f"\nLevel: {self.level}, Step: {self.step_count}, Reward: {self.player_reward}\n")
        with closing(outfile):
            return outfile.getvalue()

    def next_level(self):
        """进入下一关"""
        self.level += 1
        if self.level >= 3:
            self._update_dynamic_cliff()

        self.reset(keep_rewards=True) 
        return True
    
    def close(self):
        """关闭环境"""
        if self.window_surface is not None:
            pygame.display.quit()
            pygame.quit()


def main():
    """键盘控制的主函数"""
    import sys

    # 解析关卡参数
    level = 1
    if len(sys.argv) > 1:
        try:
            level = int(sys.argv[1])
            level = max(1, min(4, level))  # 限制在1-4level
        except ValueError:
            pass

    print(f"Starting CliffWalking - Level {level}")
    print("Controls: Arrow Keys to move, Q to quit, N for next level")

    env = CliffWalkingEnv(render_mode="human", level=4, train=False)
    #train=True——一关结束后不进入下一关，当前一关掉悬崖/碰到敌人时，分数清零、扣分、返回当前关卡的起点，step归零
    #train=False——一关结束后进入下一关，当前一关掉悬崖/碰到敌人时，分数不清零、仅扣分、返回当前关卡的起点，step一直累计，右上角分数在每关累计，直到重新进入第一关

    # 初始化pygame用于键盘事件
    pygame.init()

    done = False
    env.reset()

    while not done:
        # 处理键盘事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    done = True
                elif event.key == pygame.K_n:
                    if env.next_level():
                        print(f"Advanced to Level {env.level}!")
                    else:
                        print("Already at final level!")
                elif event.key == pygame.K_UP:
                    _, rewards, terminated, _, info = env.step(UP)
                    player_reward, enemy_rewards = rewards[0], rewards[1:]

                elif event.key == pygame.K_DOWN:
                    _, rewards, terminated, _, info = env.step(DOWN)
                    player_reward, enemy_rewards = rewards[0], rewards[1:]

                elif event.key == pygame.K_LEFT:
                    _, rewards, terminated, _, info = env.step(LEFT)
                    player_reward, enemy_rewards = rewards[0], rewards[1:]

                elif event.key == pygame.K_RIGHT:
                    _, rewards, terminated, _, info = env.step(RIGHT)
                    player_reward, enemy_rewards = rewards[0], rewards[1:]

        # 保持渲染帧率
        pygame.time.Clock().tick(10)

    env.close()
    pygame.quit()
    print("Game Over. Thanks for playing!")


if __name__ == "__main__":
    main()