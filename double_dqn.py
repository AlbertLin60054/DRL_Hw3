import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from Gridworld import Gridworld
from collections import deque
import copy

# 1. 模型定義 (與 Naive DQN 相同)
def build_model(size=4):
    l1 = size * size * 4
    l2 = 150
    l3 = 100
    l4 = 4
    model = nn.Sequential(
        nn.Linear(l1, l2),
        nn.ReLU(),
        nn.Linear(l2, l3),
        nn.ReLU(),
        nn.Linear(l3, l4)
    )
    return model

# 2. 經驗回放
class ReplayBuffer:
    def __init__(self, capacity=1000):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    def __len__(self):
        return len(self.buffer)

def train():
    epochs = 1000
    batch_size = 32
    gamma = 0.9
    epsilon = 1.0
    epsilon_min = 0.1
    epsilon_decay = 0.995
    sync_freq = 50 # 每 50 次更新同步一次 Target Network
    
    # 初始化兩個網路：主網路 (model) 與 目標網路 (target_model)
    env = Gridworld(size=4, mode='player') # HW3-2 指定使用 player 模式
    model = build_model()
    target_model = copy.deepcopy(model) # 初始時兩者相同
    target_model.eval() # 目標網路不進行梯度更新
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    replay = ReplayBuffer(1000)
    
    losses = []
    update_cnt = 0
    
    for i in range(epochs):
        game = Gridworld(size=4, mode='player')
        state_np = game.board.render_np().reshape(1, 64).astype(float)
        state = torch.from_numpy(state_np).float()
        
        status = 1
        mov = 0
        
        while status == 1:
            mov += 1
            qval = model(state)
            if random.random() < epsilon:
                action_idx = np.random.randint(0, 4)
            else:
                action_idx = torch.argmax(qval).item()
            
            action_map = ['u', 'd', 'l', 'r']
            game.makeMove(action_map[action_idx])
            
            next_state_np = game.board.render_np().reshape(1, 64).astype(float)
            next_state = torch.from_numpy(next_state_np).float()
            reward = game.reward()
            done = True if (reward != 0 or mov > 50) else False
            if done: status = 0
                
            replay.push(state, action_idx, reward, next_state, done)
            state = next_state
            
            if len(replay) > batch_size:
                update_cnt += 1
                minibatch = replay.sample(batch_size)
                state_batch = torch.cat([s for (s, a, r, ns, d) in minibatch])
                action_batch = torch.LongTensor([a for (s, a, r, ns, d) in minibatch])
                reward_batch = torch.FloatTensor([r for (s, a, r, ns, d) in minibatch])
                next_state_batch = torch.cat([ns for (s, a, r, ns, d) in minibatch])
                done_batch = torch.FloatTensor([d for (s, a, r, ns, d) in minibatch])
                
                # Double DQN 核心邏輯
                # 1. 用主網路選動作
                best_actions = torch.argmax(model(next_state_batch), dim=1).unsqueeze(1)
                # 2. 用目標網路算價值
                with torch.no_grad():
                    target_q = target_model(next_state_batch)
                    max_next_q = target_q.gather(1, best_actions).squeeze()
                
                Y = reward_batch + gamma * max_next_q * (1 - done_batch)
                X = model(state_batch).gather(1, action_batch.unsqueeze(1)).squeeze()
                
                loss = loss_fn(X, Y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                
                # 同步 Target Network
                if update_cnt % sync_freq == 0:
                    target_model.load_state_dict(model.state_dict())
        
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
        if i % 100 == 0:
            print(f"Epoch {i}, Loss: {np.mean(losses[-10:] if losses else 0):.4f}, Epsilon: {epsilon:.2f}")
            
    torch.save(model.state_dict(), "double_dqn_player_model.pth")
    print("Double DQN Training finished.")

if __name__ == "__main__":
    train()
