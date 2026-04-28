"""
基于DDPG算法训练差速驱动小车
状态: [目标相对x, 目标相对y, 小车速度, 小车角速度z] (4维)
动作: [左轮速度, 右轮速度] (2维，范围[-1, 1])
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque, namedtuple
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt
from env import DifferentialDriveEnv  # 导入您提供的环境

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 经验回放缓冲区
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))

class ReplayBuffer:
    """经验回放缓冲区"""
    def __init__(self, capacity=200000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, *args):
        """存储经验"""
        self.buffer.append(Transition(*args))
    
    def sample(self, batch_size):
        """随机采样一批经验"""
        if len(self.buffer) < batch_size:
            return None
        
        transitions = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*transitions))
        
        states = torch.FloatTensor(np.array(batch.state)).to(device)
        actions = torch.FloatTensor(np.array(batch.action)).to(device)
        next_states = torch.FloatTensor(np.array(batch.next_state)).to(device)
        rewards = torch.FloatTensor(np.array(batch.reward)).unsqueeze(1).to(device)
        dones = torch.FloatTensor(np.array(batch.done)).unsqueeze(1).to(device)
        
        return states, actions, next_states, rewards, dones
    
    def __len__(self):
        return len(self.buffer)

class Actor(nn.Module):
    """Actor网络（策略网络）"""
    def __init__(self, state_dim, action_dim, max_action=1.0, hidden_dim=256):
        super(Actor, self).__init__()
        self.max_action = max_action
        self.action_dim = action_dim
        
        # 网络架构
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()  # 输出在[-1, 1]之间
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=1.0)
                nn.init.constant_(layer.bias, 0.1)
    
    def forward(self, state):
        """前向传播"""
        return self.max_action * self.net(state)
    
    def get_action(self, state, noise_scale=0.0):
        """获取动作（带探索噪声）"""
        with torch.no_grad():
            action = self(state)
            if noise_scale > 0:
                noise = torch.randn_like(action) * noise_scale
                action = action + noise
            return torch.clamp(action, -self.max_action, self.max_action)

class Critic(nn.Module):
    """Critic网络（价值网络）- 使用双Q网络"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        
        # Q1网络
        self.q1_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Q2网络
        self.q2_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for net in [self.q1_net, self.q2_net]:
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=1.0)
                    nn.init.constant_(layer.bias, 0.1)
    
    def forward(self, state, action):
        """前向传播，返回两个Q值"""
        sa = torch.cat([state, action], dim=1)
        q1 = self.q1_net(sa)
        q2 = self.q2_net(sa)
        return q1, q2
    
    def q1(self, state, action):
        """只返回第一个Q值"""
        sa = torch.cat([state, action], dim=1)
        return self.q1_net(sa)

class DDPGAgent:
    """DDPG智能体"""
    def __init__(self, state_dim, action_dim, max_action=1.0, 
                 gamma=0.99, tau=0.005, lr_actor=3e-4, lr_critic=3e-4):
        """
        初始化DDPG智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            max_action: 最大动作值
            gamma: 折扣因子
            tau: 软更新系数
            lr_actor: Actor学习率
            lr_critic: Critic学习率
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        
        # 创建网络
        
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(capacity=200000)
        
        # 训练统计
        self.total_steps = 0
        self.train_steps = 0
        self.actor_losses = []
        self.critic_losses = []
        self.episode_rewards = []
        self.episode_lengths = []
        
        print(f"DDPG智能体初始化完成:")
        print(f"  State dim: {state_dim}")
        print(f"  Action dim: {action_dim}")
        print(f"  Max action: {max_action}")
        print(f"  Gamma: {gamma}, Tau: {tau}")
    
    def select_action(self, state, noise_scale=0.1, eval_mode=False):
        """
        选择动作
        
        Args:
            state: 当前状态
            noise_scale: 探索噪声尺度
            eval_mode: 是否为评估模式（训练时为False，测试时为True）
            
        Returns:
            action: 动作
        """
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(device)
        
        if eval_mode:
            # 评估模式：不添加噪声
            with torch.no_grad():
                action = self.actor(state_tensor).cpu().data.numpy().flatten()
        else:
            # 训练模式：添加探索噪声
            with torch.no_grad():
                action = self.actor(state_tensor).cpu().data.numpy().flatten()
            
            # 添加OU噪声（更好的探索性）
            noise = np.random.normal(0, noise_scale, size=self.action_dim)
            action = np.clip(action + noise, -self.max_action, self.max_action)
        
        return action
    
    def train_step(self, batch_size=256):
        """执行一次训练步骤"""
        if len(self.replay_buffer) < batch_size:
            return None
        
        # 从经验池采样
        batch = self.replay_buffer.sample(batch_size)
        if batch is None:
            return None
        
        states, actions, next_states, rewards, dones = batch
        
        # 更新Critic网络
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q1, target_q2 = self.critic_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)  # 取最小值减少过估计
            target_q = rewards + (1 - dones) * self.gamma * target_q
        
        # 计算当前Q值
        current_q1, current_q2 = self.critic(states, actions)
        
        # Critic损失
        critic_loss = nn.MSELoss()(current_q1, target_q) + nn.MSELoss()(current_q2, target_q)
        
        # 更新Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)  # 梯度裁剪
        self.critic_optimizer.step()
        
        # 更新Actor网络
        actor_loss = -self.critic.q1(states, self.actor(states)).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)  # 梯度裁剪
        self.actor_optimizer.step()
        
        # 软更新目标网络
        self.soft_update(self.critic, self.critic_target)
        self.soft_update(self.actor, self.actor_target)
        
        # 记录损失
        self.actor_losses.append(actor_loss.item())
        self.critic_losses.append(critic_loss.item())
        self.train_steps += 1
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'train_steps': self.train_steps
        }
    
    def soft_update(self, local_model, target_model):
        """软更新目标网络参数"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)
    
    def save(self, filename, save_dir='./models'):
        """保存模型"""
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, filename)
        
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'train_steps': self.train_steps,
        }, filepath)
        
        print(f"模型已保存到: {filepath}")
    
    def load(self, filename, save_dir='./models'):
        """加载模型"""
        filepath = os.path.join(save_dir, filename)
        
        checkpoint = torch.load(filepath, map_location=device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        self.total_steps = checkpoint.get('total_steps', 0)
        self.train_steps = checkpoint.get('train_steps', 0)
        
        print(f"模型已从 {filepath} 加载")
        print(f"已训练步数: {self.train_steps}")

def train_ddpg(env:DifferentialDriveEnv, agent:DDPGAgent, total_episodes=300, max_steps=200, 
               warmup_steps=1000, batch_size=256, save_interval=50,
               log_interval=10, eval_interval=20, eval_episodes=5):
    """
    训练DDPG智能体
    
    Args:
        env: 训练环境
        agent: DDPG智能体
        total_episodes: 总训练回合数
        max_steps: 每回合最大步数
        warmup_steps: 预热步数（随机探索）
        batch_size: 批量大小
        save_interval: 保存间隔（回合数）
        log_interval: 日志记录间隔
        eval_interval: 评估间隔
        eval_episodes: 评估回合数
    """
    
    print("开始训练DDPG智能体...")
    print(f"总回合数: {total_episodes}")
    print(f"每回合最大步数: {max_steps}")
    print(f"预热步数: {warmup_steps}")
    
    # 训练统计
    start_time = time.time()
    all_rewards = []
    all_lengths = []
    success_rates = []
    
    for episode in range(total_episodes):
        # 重置环境
        state, info = env.reset()
        episode_reward = 0
        episode_length = 0
        success = False
        
        # 初始探索噪声
        noise_scale = max(0.1, 0.3 * (1.0 - episode / (total_episodes * 0.7)))
        
        for step in range(max_steps):
            # 选择动作
            if agent.total_steps < warmup_steps:
                # 预热阶段：随机探索
                action = env.action_space.sample()
            else:
                # 训练阶段：使用策略网络
                action = agent.select_action(state, noise_scale=noise_scale, eval_mode=False)
            
            # 执行动作
            next_state, reward, terminated, truncated, info = env.step(action)
            
            # 存储经验
            done = terminated or truncated
            agent.replay_buffer.push(state, action, next_state, reward, done)
            
            # 更新智能体
            state = next_state
            episode_reward += reward
            episode_length += 1
            agent.total_steps += 1
            
            # 执行训练
            if agent.total_steps >= warmup_steps:
                train_info = agent.train_step(batch_size)
            
            # 检查是否结束
            if done:
                if info.get('success', False):
                    success = True
                break
        
        # 记录训练统计
        print(episode_reward)
        all_rewards.append(episode_reward)
        all_lengths.append(episode_length)
        agent.episode_rewards.append(episode_reward)
        agent.episode_lengths.append(episode_length)
        
        # 定期评估
        if (episode + 1) % eval_interval == 0:
            eval_reward, eval_success_rate = evaluate_agent(env, agent, eval_episodes)
            success_rates.append(eval_success_rate)
            print(f"评估回合 {episode+1}: 平均奖励={eval_reward:.2f}, 成功率={eval_success_rate*100:.1f}%")
        
        # 定期保存模型
        if (episode + 1) % save_interval == 0:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            agent.save(f"ddpg_car_ep{episode+1}_{timestamp}.pth")
        
        # 定期输出训练信息
        if (episode + 1) % log_interval == 0:
            avg_reward = np.mean(all_rewards[-log_interval:])
            avg_length = np.mean(all_lengths[-log_interval:])
            print(f"回合 {episode+1:4d}/{total_episodes} | "
                  f"奖励: {episode_reward:7.2f} | "
                  f"平均奖励: {avg_reward:7.2f} | "
                  f"步数: {episode_length:3d} | "
                  f"成功: {success} | "
                  f"总步数: {agent.total_steps:6d}")
    
    # 训练结束
    training_time = time.time() - start_time
    print(f"\n训练完成！总训练时间: {training_time:.2f}秒")
    print(f"平均回合奖励: {np.mean(all_rewards):.2f}")
    print(f"平均回合步数: {np.mean(all_lengths):.2f}")
    
    return all_rewards, all_lengths, success_rates

def evaluate_agent(env, agent, num_episodes=10, render=False):
    """
    评估智能体性能
    
    Args:
        env: 环境
        agent: DDPG智能体
        num_episodes: 评估回合数
        render: 是否渲染
        
    Returns:
        avg_reward: 平均奖励
        success_rate: 成功率
    """
    total_reward = 0
    success_count = 0
    
    for episode in range(num_episodes):
        state, info = env.reset()
        episode_reward = 0
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            # 使用评估模式（无探索噪声）
            action = agent.select_action(state, eval_mode=True)
            state, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            
            if render and episode == 0:
                env.render()
        
        total_reward += episode_reward
        if info.get('success', False):
            success_count += 1
    
    avg_reward = total_reward / num_episodes
    success_rate = success_count / num_episodes
    
    return avg_reward, success_rate

def plot_training_results(rewards, lengths, success_rates=None, window=50):
    """绘制训练结果"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 原始奖励曲线
    axes[0, 0].plot(rewards, alpha=0.6, linewidth=0.8)
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 平滑后的奖励曲线
    if len(rewards) >= window:
        smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(smoothed_rewards, linewidth=1.5, color='r')
        axes[0, 1].set_title(f'Smoothed Rewards (window={window})')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Reward')
        axes[0, 1].grid(True, alpha=0.3)
    
    # 回合长度
    axes[1, 0].plot(lengths, alpha=0.6, linewidth=0.8)
    axes[1, 0].set_title('Episode Lengths')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Steps')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 成功率
    if success_rates:
        axes[1, 1].plot(success_rates, linewidth=2, color='g', marker='o')
        axes[1, 1].set_title('Success Rate')
        axes[1, 1].set_xlabel('Evaluation Interval')
        axes[1, 1].set_ylabel('Success Rate')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_ylim([0, 1.1])
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """主训练函数"""
    # 设置随机种子
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    
    # 创建环境
    print("创建差速驱动小车环境...")
    env = DifferentialDriveEnv(
        mode="mech",
        max_steps=500,  # 每回合最大步数
        render_mode=None  # 训练时不渲染
    )
    
    # 获取状态和动作维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    print(f"\n环境信息:")
    print(f"  状态维度: {state_dim}")
    print(f"  动作维度: {action_dim}")
    print(f"  最大动作值: {max_action}")
    
    # 创建DDPG智能体
    print("\n创建DDPG智能体...")
    agent = DDPGAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        max_action=max_action,
        gamma=0.99,      # 折扣因子
        tau=0.005,       # 软更新系数
        lr_actor=1e-4,   # Actor学习率
        lr_critic=1e-3   # Critic学习率
    )
    
    # 训练参数
    training_params = {
        'total_episodes': 200,      # 总训练回合数
        'max_steps': 500,           # 每回合最大步数
        'warmup_steps': 5000,       # 预热步数
        'batch_size': 256,          # 批量大小
        'save_interval': 50,        # 保存间隔
        'log_interval': 10,         # 日志间隔
        'eval_interval': 20,        # 评估间隔
        'eval_episodes': 5          # 评估回合数
    }
    
    # 开始训练
    rewards, lengths, success_rates = train_ddpg(env, agent, **training_params)
    
    # 保存最终模型
    agent.save("ddpg_car_final.pth")
    
    # 绘制训练结果
    plot_training_results(rewards, lengths, success_rates)
    
    # 最终评估
    print("\n最终评估...")
    final_reward, final_success_rate = evaluate_agent(env, agent, num_episodes=20)
    print(f"最终评估结果:")
    print(f"  平均奖励: {final_reward:.2f}")
    print(f"  成功率: {final_success_rate*100:.1f}%")
    
    # 关闭环境
    env.close()
    
    return agent

def test_trained_model(model_path='models/ddpg_car_final.pth'):
    """测试训练好的模型"""
    # 创建环境
    env = DifferentialDriveEnv(
        mode="mech",
        max_steps=500,
        render_mode='human'  # 测试时渲染
    )
    
    # 获取状态和动作维度
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    # 创建智能体
    agent = DDPGAgent(state_dim, action_dim, max_action)
    
    # 加载模型
    if os.path.exists(model_path):
        agent.load(os.path.basename(model_path), os.path.dirname(model_path))
    else:
        print(f"模型文件 {model_path} 不存在")
        return
    
    # 测试模型
    print("测试训练好的模型...")
    
    for test_episode in range(3):
        state, info = env.reset()
        total_reward = 0
        done = False
        
        print(f"\n测试回合 {test_episode + 1}:")
        print(f"  目标位置: {info['target_position'][:2]}")
        
        while not done:
            # 使用训练好的策略
            action = agent.select_action(state, eval_mode=True)
            state, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            done = terminated or truncated
            
            # 渲染
            env.render()
        
        print(f"  回合奖励: {total_reward:.2f}")
        print(f"  是否成功: {info.get('success', False)}")
        print(f"  最终距离: {info.get('distance_to_target', 0):.3f}m")
    
    env.close()

if __name__ == "__main__":
    # 训练模型
    trained_agent = main()
    
    # 测试模型（取消注释以测试）
    # test_trained_model('models/ddpg_car_final.pth')