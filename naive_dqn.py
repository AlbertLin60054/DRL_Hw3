import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from Gridworld import Gridworld
from collections import deque

# 1. 定義神經網路模型 (Naive DQN)
def build_model(size=4):
    l1 = size * size * 4 # 4x4 網格, 每個格子 4 個通道 (Player, Goal, Pit, Wall)
    l2 = 150
    l3 = 100
    l4 = 4 # 4 個動作 (Up, Down, Left, Right)
    
    model = nn.Sequential(
        nn.Linear(l1, l2),
        nn.ReLU(),
        nn.Linear(l2, l3),
        nn.ReLU(),
        nn.Linear(l3, l4)
    )
    return model

# 2. 經驗回放池 (Experience Replay Buffer)
class ReplayBuffer:
    def __init__(self, capacity=1000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)

# 3. 訓練函數
def train():
    epochs = 1000
    batch_size = 32
    gamma = 0.9
    epsilon = 1.0
    epsilon_min = 0.1
    epsilon_decay = 0.995
    
    # 初始化環境與模型
    env = Gridworld(size=4, mode='static')
    model = build_model()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    replay = ReplayBuffer(1000)
    
    losses = []
    
    for i in range(epochs):
        game = Gridworld(size=4, mode='static')
        state_np = game.board.render_np().reshape(1, 64).astype(float)
        state = torch.from_numpy(state_np).float()
        
        status = 1 # 1: 進行中
        mov = 0
        
        while status == 1:
            mov += 1
            # Epsilon-greedy 策略
            qval = model(state)
            qval_np = qval.data.numpy()
            
            if random.random() < epsilon:
                action_idx = np.random.randint(0, 4)
            else:
                action_idx = np.argmax(qval_np)
            
            action_map = ['u', 'd', 'l', 'r']
            action = action_map[action_idx]
            
            # 執行動作
            game.makeMove(action)
            next_state_np = game.board.render_np().reshape(1, 64).astype(float)
            next_state = torch.from_numpy(next_state_np).float()
            reward = game.reward()
            
            # 判斷是否結束
            if reward != 0 or mov > 50:
                status = 0
                done = True
            else:
                done = False
                
            # 儲存經驗
            replay.push(state, action_idx, reward, next_state, done)
            state = next_state
            
            # 經驗回放訓練
            if len(replay) > batch_size:
                minibatch = replay.sample(batch_size)
                
                state_batch = torch.cat([s for (s, a, r, ns, d) in minibatch])
                action_batch = torch.Tensor([a for (s, a, r, ns, d) in minibatch])
                reward_batch = torch.Tensor([r for (s, a, r, ns, d) in minibatch])
                next_state_batch = torch.cat([ns for (s, a, r, ns, d) in minibatch])
                done_batch = torch.Tensor([d for (s, a, r, ns, d) in minibatch])
                
                Q1 = model(state_batch)
                with torch.no_grad():
                    Q2 = model(next_state_batch)
                
                Y = reward_batch + gamma * torch.max(Q2, dim=1)[0] * (1 - done_batch)
                X = Q1.gather(dim=1, index=action_batch.long().unsqueeze(dim=1)).squeeze()
                
                loss = loss_fn(X, Y.detach())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
        if i % 100 == 0:
            print(f"Epoch {i}, Loss: {np.mean(losses[-10:] if losses else 0):.4f}, Epsilon: {epsilon:.2f}")
            
    torch.save(model.state_dict(), "dqn_static_model.pth")
    print("Training finished. Model saved.")

if __name__ == "__main__":
    train()
