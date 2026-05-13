import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from Gridworld import Gridworld
from collections import deque

# 1. Dueling DQN 網路架構
class DuelingDQN(nn.Module):
    def __init__(self, input_dim=64, output_dim=4):
        super(DuelingDQN, self).__init__()
        # 共享特徵層
        self.feature = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU()
        )
        # 狀態價值流 (Value Stream)
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        # 動作優勢流 (Advantage Stream)
        self.adv_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        features = self.feature(x)
        value = self.value_stream(features)
        adv = self.adv_stream(features)
        # 結合公式：Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        return value + (adv - adv.mean(dim=1, keepdim=True))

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
    
    env = Gridworld(size=4, mode='player') # HW3-2 指定使用 player 模式
    model = DuelingDQN(input_dim=64, output_dim=4)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    replay = ReplayBuffer(1000)
    
    losses = []
    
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
                minibatch = replay.sample(batch_size)
                state_batch = torch.cat([s for (s, a, r, ns, d) in minibatch])
                action_batch = torch.LongTensor([a for (s, a, r, ns, d) in minibatch])
                reward_batch = torch.FloatTensor([r for (s, a, r, ns, d) in minibatch])
                next_state_batch = torch.cat([ns for (s, a, r, ns, d) in minibatch])
                done_batch = torch.FloatTensor([d for (s, a, r, ns, d) in minibatch])
                
                Q1 = model(state_batch)
                with torch.no_grad():
                    Q2 = model(next_state_batch)
                
                Y = reward_batch + gamma * torch.max(Q2, dim=1)[0] * (1 - done_batch)
                X = Q1.gather(1, action_batch.unsqueeze(1)).squeeze()
                
                loss = loss_fn(X, Y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
        if i % 100 == 0:
            print(f"Epoch {i}, Loss: {np.mean(losses[-10:] if losses else 0):.4f}, Epsilon: {epsilon:.2f}")
            
    torch.save(model.state_dict(), "dueling_dqn_player_model.pth")
    print("Dueling DQN Training finished.")

if __name__ == "__main__":
    train()
