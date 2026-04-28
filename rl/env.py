import numpy as np
import gymnasium
from gymnasium import spaces
from typing import Tuple, Dict, Optional
from final_homework.car import DifferentialDriveCar
from final_homework.vision.camera_projection import CameraProjection
from final_homework.vision.main import Mono3DDetector  # 导入你的视觉模型
import torch
import torch.nn as nn
import sys
import cv2
sys.path.append("final_homework/vision")
MAX_WHEEL_SPEED = 3

class DifferentialDriveEnv(gymnasium.Env):
    """
    差速驱动小车强化学习环境
    
    状态空间 (state space):
        [目标点相对x坐标, 目标点相对y坐标]
    
    动作空间 (action space):
        [左轮速度, 右轮速度] ∈ [-1.0, 1.0] (归一化后映射到实际轮速)
    """
    
    def __init__(self, mode: str = "mech", max_steps: int = 1000, render_mode: Optional[str] = None,
                 vision_model_path: Optional[str] = None, use_vision: bool = True):
        """
        初始化环境
        
        Args:
            mode: 运行模式
            max_steps: 每个episode的最大步数
            render_mode: 渲染模式
        """
        super().__init__()
        
        # 初始化小车控制器和坐标计算器
        self.car = DifferentialDriveCar()
        self.mode = mode
        
        self.visual_noise_std = 0.03  # 视觉定位噪声标准差（米），3cm误差
        self.use_vision = use_vision
        if use_vision and vision_model_path:
            self.vision_model = self._load_vision_model(vision_model_path)
            self.cam_proj = CameraProjection(device='cuda' if torch.cuda.is_available() else 'cpu')
            self.vision_model.eval()
        else:
            self.vision_model = None
        
        # 环境参数
        self.max_steps = max_steps
        self.step_count = 0
        self.render_mode = render_mode
        
        # 定义动作空间：左右轮速度，范围[-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, 
            high=1.0, 
            shape=(2,), 
            dtype=np.float32
        )
        
        # 定义状态空间
        # 状态包括：[目标相对x, 目标相对y, 小车速度大小, 小车角速度z分量]
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(2,), 
            dtype=np.float32
        )
        
        # 奖励函数参数
        self.distance_weight = 2.0      # 距离惩罚权重
        self.negative_distance_weight = 20  
        self.positive_distance_weight = 2.0  # 正距离奖励权重
        self.positive_angle_weight = 0.2         # 角度惩罚权重
        self.negative_angle_weight = 2
        self.speed_weight = 3.0         # 速度奖励权重
        self.success_reward = 100.0      # 成功到达奖励
        self.step_penalty = -0.01         # 每步惩罚
        self.angular_velocity_weight = -0.1  # 角速度惩罚权重
        self.timeout_penalty = -50.0     # 超时惩罚
        
        # 目标设置
        self.target_reached_threshold = 0.3  # 到达目标的距离阈值(m)
        self.target_x = 0.0
        self.target_y = 0.0
        
        # 状态历史记录
        self.state_history = []
        self.action_history = []
        self.reward_history = []

    def _load_vision_model(self, model_path):
        """加载视觉定位模型"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = Mono3DDetector(device=device)
        
        # 加载权重（处理新旧模型兼容）
        state_dict = torch.load(model_path, map_location=device)
        
        # 如果旧模型没有confidence_head，需要处理
        if 'confidence_head.0.weight' not in state_dict:
            # 只加载匹配的权重
            model_state = model.state_dict()
            filtered_dict = {k: v for k, v in state_dict.items() 
                           if k in model_state and v.shape == model_state[k].shape}
            model_state.update(filtered_dict)
            model.load_state_dict(model_state, strict=False)
            print(f"Loaded {len(filtered_dict)}/{len(model_state)} layers from {model_path}")
        else:
            model.load_state_dict(state_dict)
        
        model = model.to(device)
        model.eval()
        return model
    
    def get_vision_position(self):
        """使用视觉模型获取目标相对位置"""
        if self.vision_model is None:
            return None
        
        # 获取当前RGB图像
        img = self.car.get_camera_image()
        
        # 预处理
        img_resized = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(next(self.vision_model.parameters()).device)
        
        # 推理
        with torch.no_grad():
            uv_norm, depth_norm, confidence = self.vision_model(img_tensor)
        
        # 检查置信度
        if confidence.item() < 0.5:
            # 目标不可见，返回 None 或大距离
            return None
        
        # 反投影到相机坐标系
        u = uv_norm[0, 0].item() * self.cam_proj.width
        v = uv_norm[0, 1].item() * self.cam_proj.height
        depth = depth_norm.item() * (0.7 - 0.2) + 0.2
        
        # 相机坐标系到小车坐标系
        pos_cam = self.cam_proj.unproject_2d_to_3d(u, v, depth)  # [x, y, z]
        
        # 添加模拟噪声（模拟真实场景误差）
        if self.visual_noise_std > 0:
            pos_cam[0] += np.random.normal(0, self.visual_noise_std)
            pos_cam[1] += np.random.normal(0, self.visual_noise_std)
        
        return {
            'x': pos_cam[0],      # 前方距离
            'y': pos_cam[1],      # 左右偏移
            'z': pos_cam[2],      # 高度（通常用不到）
            'confidence': confidence.item()
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        重置环境到初始状态
        
        Args:
            seed: 随机种子
            options: 额外选项
            
        Returns:
            observation: 初始状态
            info: 信息字典
        """
        super().reset(seed=seed)
        
        # 重置小车
        self.car.reset()

        self.step_count = 0
        
        # 清空历史记录
        self.state_history = []
        self.action_history = []
        self.reward_history = []

        self.car.init_target_pos(True) # 默认在视野内
        # 获取初始状态
        state = self._get_observation()
        self.state_history.append(state)
        
        info = {
            'target_position': [self.target_x, self.target_y, 0.08],
            'car_position': self.car.get_car_state_simple()['position'].tolist(),
            'step_count': self.step_count
        }
        
        return state.astype(np.float32), info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行一步动作
        
        Args:
            action: 动作数组 [左轮速度, 右轮速度]，范围[-1, 1]
            
        Returns:
            observation: 新状态
            reward: 奖励值
            terminated: 是否终止（任务完成）
            truncated: 是否截断（超过最大步数）
            info: 信息字典
        """
        # 确保动作在合法范围内
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        control_left = action[0] * MAX_WHEEL_SPEED
        control_right = action[1] * MAX_WHEEL_SPEED
        
        # 应用控制指令
        self.car.set_wheel_velocities(control_left, control_right)
        self.car.step()
        
        # 获取新状态
        observation = self._get_observation()
        self.step_count += 1
        
        # 计算奖励
        reward, terminated, truncated = self._calculate_reward(observation)
        
        # 记录历史
        self.state_history.append(observation)
        self.action_history.append(action)
        self.reward_history.append(reward)
        
        # 检查是否终止或截断
        truncated = self.step_count >= self.max_steps
        if truncated:
            pass
            #reward += self.timeout_penalty
        
        # 收集信息
        info = self._get_info()
        
        return observation.astype(np.float32), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """获取当前观察状态（支持视觉模式）"""
        if self.use_vision and self.vision_model is not None:
            # 使用视觉定位
            vision_pos = self.get_vision_position()
            
            if vision_pos is None or vision_pos['confidence'] < 0.5:
                # 目标不可见，返回大距离值
                state = np.array([10.0, 0.0], dtype=np.float32)
            else:
                state = np.array([vision_pos['x'], vision_pos['y']], dtype=np.float32)
        else:
            # 使用真值（Ground Truth）
            relative_info = self.car.get_relative_pos()
            state = np.array([-1 * relative_info['x'], relative_info['y']], dtype=np.float32)
        
        # 添加状态噪声（可选，增加鲁棒性）
        if self.use_vision and self.visual_noise_std > 0:
            state += np.random.normal(0, self.visual_noise_std, size=state.shape)
        
        return state
    
    def _calculate_reward(self, state: np.ndarray) -> Tuple[float, bool, bool]:
        """
        计算奖励值
        
        Args:
            state: 当前状态
            
        Returns:
            reward: 奖励值
            terminated: 是否终止
            info: 附加信息
        """
        # 从状态中提取信息
        target_rel_x, target_rel_y= state
                #target_rel_x, target_rel_y, speed, angular_vel_z = state
        distance = np.sqrt(target_rel_x**2 + target_rel_y**2)
        
        # 基础奖励
        reward = 0.0
        terminated = False
        
        # 1. 距离惩罚（鼓励靠近目标）
        #reward += self.distance_weight * (7-distance)
        lst_x,lst_y = self.state_history[-1][0],self.state_history[-1][1]
        lst_distance = np.sqrt(lst_x**2 + lst_y**2)
        lst_angle = np.rad2deg(np.arctan2(lst_y, lst_x))
        Ddistance = lst_distance-distance
        if Ddistance < 0:
            reward += self.negative_distance_weight * Ddistance
        if Ddistance > 0:
            reward += self.positive_distance_weight * Ddistance
        angle = np.rad2deg(np.arctan2(target_rel_y, target_rel_x))
        Dangle = abs(lst_angle)-abs(angle)
        if Dangle <0:
            reward += self.negative_angle_weight * Dangle
        else:
            reward += self.positive_angle_weight * Dangle
        #reward += self.speed_weight * (3*speed-speed**2-1.5)
        
        # 2. 每步小惩罚（鼓励高效完成任务）
        #reward += self.step_penalty*np.sqrt(self.step_count)
        
        # 3. 角速度惩罚（鼓励稳定行驶）
        # reward += self.angular_velocity_weight * abs(angular_vel_z)
        
        # 4. 检查是否到达目标
        if distance < self.target_reached_threshold:
            reward += self.success_reward
            terminated = True
            #print("success ",self.step_count)
        
        return reward, terminated, False
    
    def _get_info(self) -> Dict:
        """获取环境信息"""
        rel_cam = self.car.get_relative_pos()
        left_wheel_vel, right_wheel_vel = self.car.get_wheel_velocities()
        
        info = {
            'step': self.step_count,
            'target_relative_y': rel_cam[1],
            'distance_to_target': np.sqrt(rel_cam[0]**2 + rel_cam[1]**2),
            'left_wheel_velocity': left_wheel_vel,
            'right_wheel_velocity': right_wheel_vel,
            'success': False
        }
        
        if info['distance_to_target'] < self.target_reached_threshold:
            info['success'] = True
        
        return info
    
    def render(self, mode: str = 'human'):
        """
        渲染环境
        
        Args:
            mode: 渲染模式
        """
        if mode == 'human':
            # 获取小车和目标位置
            relative_pos = self.car.get_relative_pos()
            
            print(f"\nStep: {self.step_count}")
            print(f"Distance to target: {np.sqrt((relative_pos[0])**2 + (relative_pos[1])**2):.2f}m")
            
            return f"Step {self.step_count}: relative position is ({relative_pos[0]:.2f}, {relative_pos[1]:.2f})"
        
        elif mode == 'rgb_array':
            # 如果需要可视化图像，可以返回numpy数组
            # 这里简化处理，实际使用时可以集成MuJoCo的渲染
            return None
    
    def close(self):
        """关闭环境，清理资源"""
        # 如果有需要清理的资源，在这里处理
        pass
    
    def get_trajectory(self) -> Dict:
        """获取轨迹历史"""
        return {
            'states': np.array(self.state_history),
            'actions': np.array(self.action_history) if self.action_history else None,
            'rewards': np.array(self.reward_history) if self.reward_history else None,
            'trajectory': self.car.trajectory
        }


# 环境注册函数
def make_differential_drive_env(**kwargs):
    """
    创建差速驱动小车环境的工厂函数
    
    Args:
        **kwargs: 传递给环境的参数
        
    Returns:
        DifferentialDriveEnv: 环境实例
    """
    return DifferentialDriveEnv(**kwargs)


# 测试代码
if __name__ == "__main__":
    # 创建环境
    env = DifferentialDriveEnv(max_steps=200, render_mode='human')

    # 测试环境
    print("测试环境...")
    state, info = env.reset()
    print(f"初始状态: {state}")
    print(f"初始信息: {info}")
    
    # 运行一个简单测试
    for i in range(20):
        # 随机动作
        action = np.random.uniform(-1, 1, size=2)
        
        # 执行一步
        next_state, reward, terminated, truncated, info = env.step(action)
        
        # 打印信息
        print(f"\nStep {i}:")
        print(f"  Action: {action}")
        print(f"  State: {next_state}")
        print(f"  Reward: {reward:.3f}")
        print(f"  Terminated: {terminated}, Truncated: {truncated}")
        
        if terminated or truncated:
            print("Episode结束!")
            break
    
    # 获取轨迹
    trajectory = env.get_trajectory()
    print(f"\n轨迹长度: {len(trajectory['states'])}")
    
    env.close()