import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl
import random
import numpy as np
from collections import deque
from Gridworld import Gridworld

# 1. 定義增強版 Dueling 網路架構
class DuelingNet(nn.Module):
    def __init__(self, input_dim=64, output_dim=4):
        super(DuelingNet, self).__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU()
        )
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.adv_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        features = self.feature(x)
        value = self.value_stream(features)
        adv = self.adv_stream(features)
        return value + (adv - adv.mean(dim=1, keepdim=True))

# 2. PyTorch Lightning 封裝
class LightningDQN(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = DuelingNet()
        self.target_model = DuelingNet()
        self.target_model.load_state_dict(self.model.state_dict())
        
        self.replay_buffer = deque(maxlen=2000)
        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.997 # 針對 random 模式稍微慢一點衰減
        self.batch_size = 64
        self.lr = 1e-3
        self.sync_freq = 100
        self.update_count = 0
        
        self.env = Gridworld(size=4, mode='random')
        self.automatic_optimization = False # 手動控制優化過程

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        # 這裡實作訓練邏輯
        opt = self.optimizers()
        
        # 1. 採集經驗 (這裡為了 Lightning 結構簡化，假設外部傳入或在 step 中模擬)
        # 實際上 DRL 常用自定義 Loop，Lightning 適合封裝其中的更新步驟
        pass

    def run_n_steps(self, n=1000):
        # 因為 DRL 與一般影像分類不同，我們建立一個手動訓練迴圈
        optimizer = optim.Adam(self.parameters(), lr=self.lr)
        # Training Tip: 加入學習率調度器
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=300, gamma=0.5)
        loss_fn = nn.MSELoss()
        
        for i in range(n):
            game = Gridworld(size=4, mode='random')
            state_np = game.board.render_np().reshape(1, 64).astype(float)
            state = torch.from_numpy(state_np).float()
            
            done = False
            mov = 0
            while not done:
                mov += 1
                qval = self.model(state)
                if random.random() < self.epsilon:
                    action_idx = random.randint(0, 3)
                else:
                    action_idx = torch.argmax(qval).item()
                
                action_map = ['u', 'd', 'l', 'r']
                game.makeMove(action_map[action_idx])
                
                next_state_np = game.board.render_np().reshape(1, 64).astype(float)
                next_state = torch.from_numpy(next_state_np).float()
                reward = game.reward()
                done = (reward != 0 or mov > 50)
                
                self.replay_buffer.append((state, action_idx, reward, next_state, done))
                state = next_state
                
                if len(self.replay_buffer) > self.batch_size:
                    self.update_count += 1
                    minibatch = random.sample(self.replay_buffer, self.batch_size)
                    s_b = torch.cat([x[0] for x in minibatch])
                    a_b = torch.LongTensor([x[1] for x in minibatch])
                    r_b = torch.FloatTensor([x[2] for x in minibatch])
                    ns_b = torch.cat([x[3] for x in minibatch])
                    d_b = torch.FloatTensor([x[4] for x in minibatch])
                    
                    # Double DQN 更新
                    best_a = torch.argmax(self.model(ns_b), dim=1).unsqueeze(1)
                    with torch.no_grad():
                        target_q = self.target_model(ns_b).gather(1, best_a).squeeze()
                    
                    target = r_b + self.gamma * target_q * (1 - d_b)
                    current = self.model(s_b).gather(1, a_b.unsqueeze(1)).squeeze()
                    
                    loss = loss_fn(current, target)
                    optimizer.zero_grad()
                    loss.backward()
                    
                    # Training Tip: Gradient Clipping (梯度裁剪)
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    
                    if self.update_count % self.sync_freq == 0:
                        self.target_model.load_state_dict(self.model.state_dict())
            
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            
            scheduler.step() # 更新學習率
            
            if i % 100 == 0:
                print(f"Random Mode Epoch {i}, Epsilon: {self.epsilon:.2f}, LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        print("Training on Random Mode Finished.")

if __name__ == "__main__":
    dqn_module = LightningDQN()
    dqn_module.run_n_steps(1000)
    torch.save(dqn_module.model.state_dict(), "lightning_dqn_random_model.pth")
