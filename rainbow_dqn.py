import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from Gridworld import Gridworld
from collections import deque

# 1. Dueling 網路架構 (用於 Rainbow)
class DuelingNet(nn.Module):
    def __init__(self, input_dim=64, output_dim=4):
        super(DuelingNet, self).__init__()
        self.feature = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU())
        self.value_stream = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv_stream = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, output_dim))

    def forward(self, x):
        features = self.feature(x)
        value = self.value_stream(features)
        adv = self.adv_stream(features)
        return value + (adv - adv.mean(dim=1, keepdim=True))

# 2. 優先經驗回放 (Prioritized Experience Replay - 簡化版)
class PrioritizedReplayBuffer:
    def __init__(self, capacity=2000):
        self.buffer = []
        self.priorities = []
        self.capacity = capacity
        self.alpha = 0.6 # 優先權重係數

    def push(self, state, action, reward, next_state, done):
        max_prio = max(self.priorities) if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
            self.priorities.append(max_prio)
        else:
            idx = random.randint(0, self.capacity - 1)
            self.buffer[idx] = (state, action, reward, next_state, done)
            self.priorities[idx] = max_prio

    def sample(self, batch_size):
        prios = np.array(self.priorities)
        probs = prios ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        return samples, indices

    def update_priorities(self, indices, errors):
        for idx, error in zip(indices, errors):
            self.priorities[idx] = abs(error) + 1e-5 # 防止權重變成 0

    def __len__(self):
        return len(self.buffer)

# 3. Rainbow-Lite 訓練
def train():
    epochs = 1000
    n_step = 3 # Multi-step DQN
    gamma = 0.9
    batch_size = 32
    sync_freq = 100
    
    env = Gridworld(size=4, mode='random')
    model = DuelingNet()
    target_model = DuelingNet()
    target_model.load_state_dict(model.state_dict())
    
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    replay = PrioritizedReplayBuffer(2000)
    
    epsilon = 1.0
    epsilon_min = 0.1
    epsilon_decay = 0.998
    
    for i in range(epochs):
        game = Gridworld(size=4, mode='random')
        state_np = game.board.render_np().reshape(1, 64).astype(float)
        state = torch.from_numpy(state_np).float()
        
        mov = 0
        done = False
        n_step_buffer = deque(maxlen=n_step)
        
        while not done:
            mov += 1
            qval = model(state)
            action_idx = random.randint(0, 3) if random.random() < epsilon else torch.argmax(qval).item()
            
            action_map = ['u', 'd', 'l', 'r']
            game.makeMove(action_map[action_idx])
            
            reward = game.reward()
            next_state_np = game.board.render_np().reshape(1, 64).astype(float)
            next_state = torch.from_numpy(next_state_np).float()
            done = (reward != 0 or mov > 50)
            
            n_step_buffer.append((state, action_idx, reward, next_state, done))
            
            # 當 buffer 滿了或是結束時，計算 Multi-step reward 並存入 Replay
            if len(n_step_buffer) == n_step or done:
                # 計算 n-step return
                s_0, a_0, _, _, _ = n_step_buffer[0]
                _, _, _, s_n, d_n = n_step_buffer[-1]
                # 簡化計算：只取第一步的動作和最後一步的狀態
                sum_reward = sum([n_step_buffer[k][2] * (gamma**k) for k in range(len(n_step_buffer))])
                replay.push(s_0, a_0, sum_reward, s_n, d_n)
            
            state = next_state
            
            if len(replay) > batch_size:
                samples, indices = replay.sample(batch_size)
                s_b = torch.cat([x[0] for x in samples])
                a_b = torch.LongTensor([x[1] for x in samples])
                r_b = torch.FloatTensor([x[2] for x in samples])
                ns_b = torch.cat([x[3] for x in samples])
                d_b = torch.FloatTensor([x[4] for x in samples])
                
                # Double DQN 更新邏輯
                best_a = torch.argmax(model(ns_b), dim=1).unsqueeze(1)
                with torch.no_grad():
                    target_q = target_model(ns_b).gather(1, best_a).squeeze()
                
                Y = r_b + (gamma**n_step) * target_q * (1 - d_b)
                current_q = model(s_b).gather(1, a_b.unsqueeze(1)).squeeze()
                
                # 計算 TD Error 用於更新優先權
                errors = torch.abs(current_q - Y).detach().numpy()
                replay.update_priorities(indices, errors)
                
                loss = nn.MSELoss()(current_q, Y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
        if i % 100 == 0:
            target_model.load_state_dict(model.state_dict())
            print(f"Rainbow-Lite Epoch {i}, Epsilon: {epsilon:.2f}")

    torch.save(model.state_dict(), "rainbow_dqn_random_model.pth")
    print("Rainbow-Lite Training Finished.")

if __name__ == "__main__":
    train()
