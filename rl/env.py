import numpy as np
import gymnasium
from gymnasium import spaces
from typing import Tuple, Dict, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/vision") 
from car import DifferentialDriveCar
from vision.camera_projection import CameraProjection
from vision.main import Mono3DDetector_Use


MAX_WHEEL_SPEED = 3

class DifferentialDriveEnv(gymnasium.Env):
    def __init__(self, mode: str = "mech", max_steps: int = 1000, render_mode: Optional[str] = None,
                 vision_model_path: Optional[str] = "final_homework\\vision\\model_5(v4).pth", use_vision: bool = True, 
                 render_delay = 0.1):
        super().__init__()
        
        self.render_delay = render_delay  # 渲染延时（秒）
        # 初始化小车
        self.car = DifferentialDriveCar()
        self.mode = mode
        
        self.visual_noise_std = 0.03
        self.use_vision = use_vision
        if use_vision and vision_model_path:
            self.vision_model = Mono3DDetector_Use(CameraProjection(), vision_model_path)
        else:
            self.vision_model = None
        
        # 环境参数
        self.max_steps = max_steps
        self.step_count = 0
        self.render_mode = render_mode
        
        # 动作空间
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        # 状态空间
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32
        )
        
        # 奖励参数（保持不变）
        self.negative_distance_weight = 20
        self.positive_distance_weight = 2.0
        self.positive_angle_weight = 0.2
        self.negative_angle_weight = 2
        self.success_reward = 100.0
        self.target_reached_threshold = 0.3
        self.target_x = 0.0
        self.target_y = 0.0
        
        # 历史记录
        self.state_history = []
        self.action_history = []
        self.reward_history = []
        
        # 可视化相关
        self.viewer = None
        self.viewer_width = 800
        self.viewer_height = 600
    
    def get_vision_position(self):
        """使用视觉模型获取目标相对位置"""
        if self.vision_model is None:
            return None
        
        img = self.car.get_camera_image()
        pos_cam, confidence = self.vision_model.forward(img)
        if confidence < 0.5:
            return None
        
        if self.visual_noise_std > 0:
            pos_cam[0] += np.random.normal(0, self.visual_noise_std)
            pos_cam[1] += np.random.normal(0, self.visual_noise_std)
        
        return {
            'x': pos_cam[0],
            'y': pos_cam[1],
            'z': pos_cam[2],
            'confidence': confidence
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        self.car.reset()
        self.step_count = 0
        
        self.state_history = []
        self.action_history = []
        self.reward_history = []
        
        self.car.init_target_pos(True)
        
        state = self._get_observation()
        self.state_history.append(state)
        
        # 获取目标位置
        rel_pos = self.car.get_relative_pos()
        self.target_x = -rel_pos[0]
        self.target_y = -rel_pos[1]
        
        info = {
            'target_position': [self.target_x, self.target_y, 0.08],
            'step_count': self.step_count
        }
        # 如果 render_mode 是 'human'，初始化可视化窗口
        if self.render_mode == 'human':
            self._init_viewer()
        
        return state.astype(np.float32), info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        control_left = action[0] * MAX_WHEEL_SPEED
        control_right = action[1] * MAX_WHEEL_SPEED
        
        self.car.set_motor_velocities(control_left, control_right)
        self.car.step()
        
        observation = self._get_observation()
        self.step_count += 1
        
        reward, terminated, truncated = self._calculate_reward(observation)
        
        self.state_history.append(observation)
        self.action_history.append(action)
        self.reward_history.append(reward)
        
        truncated = self.step_count >= self.max_steps
        info = self._get_info()
        
        if self.render_delay > 0:
            import time
            time.sleep(self.render_delay)
        if self.render_mode == 'human':
            self._render_viewer()
        
        return observation.astype(np.float32), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        if self.use_vision and self.vision_model is not None:
            vision_pos = self.get_vision_position()
            if vision_pos is None or vision_pos['confidence'] < 0.5:
                state = np.array([10.0, 0.0], dtype=np.float32)
            else:
                state = np.array([vision_pos['x'], vision_pos['y']], dtype=np.float32)
        else:
            rel_pos = self.car.get_relative_pos()
            state = np.array([-1*rel_pos[0], -1*rel_pos[1]], dtype=np.float32)
        
        # if self.use_vision and self.visual_noise_std > 0:
        #     state += np.random.normal(0, self.visual_noise_std, size=state.shape)
            
        return state
    
    def _calculate_reward(self, state: np.ndarray) -> Tuple[float, bool, bool]:
        target_rel_x, target_rel_y = state
        distance = np.sqrt(target_rel_x**2 + target_rel_y**2)
        
        reward = 0.0
        terminated = False
        
        if len(self.state_history) >= 2:
            lst_x, lst_y = self.state_history[-1][0], self.state_history[-1][1]
            lst_distance = np.sqrt(lst_x**2 + lst_y**2)
            lst_angle = np.rad2deg(np.arctan2(lst_y, lst_x))
            
            Ddistance = lst_distance - distance
            if Ddistance < 0:
                reward += self.negative_distance_weight * Ddistance
            if Ddistance > 0:
                reward += self.positive_distance_weight * Ddistance
            
            angle = np.rad2deg(np.arctan2(target_rel_y, target_rel_x))
            Dangle = abs(lst_angle) - abs(angle)
            if Dangle < 0:
                reward += self.negative_angle_weight * Dangle
            else:
                reward += self.positive_angle_weight * Dangle
        
        if distance < self.target_reached_threshold:
            reward += self.success_reward
            terminated = True
        
        return reward, terminated, False
    
    def _get_info(self) -> Dict:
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
    
    def _init_viewer(self):
        """初始化可视化窗口"""
        try:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(
                self.car.model, 
                self.car.data,
            )
            print("MuJoCo 可视化窗口已启动")
        except Exception as e:
            print(f"无法启动 MuJoCo 可视化: {e}")
            print("尝试使用 simple 渲染模式...")
            self.render_mode = 'simple'
    
    def _render_viewer(self):
        """更新可视化"""
        if self.viewer is not None:
            self.viewer.sync()
    
    def render(self, mode: str = 'human'):
        """
        渲染环境
        Args:
            mode: 
                'human' - MuJoCo 原生可视化（3D）
                'simple' - 控制台打印信息
        """
        if mode == 'human':
            if self.viewer is None:
                self._init_viewer()
            else:
                self._render_viewer()
        elif mode == 'simple':
            rel_pos = self.car.get_relative_pos()
            distance = np.sqrt(rel_pos[0]**2 + rel_pos[1]**2)
            print(f"Step {self.step_count}: Distance={distance:.3f}m", f"Pos=({rel_pos[0]:.3f}, {rel_pos[1]:.3f})")
    
    def close(self):
        """关闭环境"""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


def make_differential_drive_env(**kwargs):
    return DifferentialDriveEnv(**kwargs)


if __name__ == "__main__":
    # 测试可视化
    env = DifferentialDriveEnv(
        max_steps=500,
        render_mode='human',  # 使用 MuJoCo 原生可视化
        use_vision=False      # 使用真值（不加载视觉模型）
    )
    
    print("测试环境可视化...")
    print("按 ESC 可退出，按空格暂停/继续")
    
    state, info = env.reset()
    print(f"初始状态: {state}")
    
    # 简单的控制逻辑：直线行驶
    action = np.array([0.5, 0.5])  # 直行
    
    for step in range(500):
        state, reward, terminated, truncated, info = env.step(action)
        
        # 打印信息
        if step % 50 == 0:
            rel_pos = env.car.get_relative_pos()
            print(f"Step {step}: Distance={np.sqrt(rel_pos[0]**2 + rel_pos[1]**2):.3f}m")
        
        # if terminated or truncated:
        #     print(f"Episode结束! Success: {info['success']}")
        #     break
    
    env.close()