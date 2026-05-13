# GridWorld Reinforcement Learning Lab (DQN Variants)

本專案實作了多種深度 Q 網路 (Deep Q-Network, DQN) 的進階變體，並在經典的 **GridWorld (網格世界)** 環境中進行訓練與測試。本專案內容涵蓋了從基礎的經驗回放 (Experience Replay) 到整合式的 Rainbow DQN 演算法。

## 🎮 環境描述 (GridWorld)

環境基於《Deep Reinforcement Learning in Action》教材實作，包含以下物件：
- **P (Player)**: 代理人 (Agent)。
- **+ (Goal)**: 終點，獎勵 +1。
- **- (Pit)**: 陷阱，獎勵 -1。
- **W (Wall)**: 牆壁，無法穿過。

### 支援模式：
1. **Static Mode**: 所有物件位置固定，用於驗證基礎邏輯。
2. **Player Mode**: 僅玩家起始位置隨機，測試策略泛化能力。
3. **Random Mode**: 所有物件（玩家、終點、陷阱、牆壁）位置皆隨機，難度最高。

---

## 🚀 實作演算法清單

### 1. Naive DQN (HW3-1)
- **核心技術**: Experience Replay Buffer (經驗回放池)。
- **目標模式**: `static`
- **執行腳本**: `python naive_dqn.py`

### 2. Double & Dueling DQN (HW3-2)
- **Double DQN**: 引入 Target Network (目標網路) 解決 Q 值過度估計 (Overestimation) 問題。
- **Dueling DQN**: 將網路拆分為狀態價值流 (Value) 與動作優勢流 (Advantage)。
- **目標模式**: `player`
- **執行腳本**: `python double_dqn.py` / `python dueling_dqn.py`

### 3. Enhanced DQN with PyTorch Lightning (HW3-3)
- **技術亮點**: 使用 **PyTorch Lightning** 框架重構，並整合 **Gradient Clipping** 與 **Learning Rate Scheduling**。
- **目標模式**: `random`
- **執行腳本**: `python lightning_dqn.py`

### 4. Rainbow-Lite DQN (HW3-4 加分題)
- **整合技術**: Double DQN + Dueling DQN + **Prioritized Experience Replay (PER)** + **Multi-step Learning (N=3)**。
- **目標模式**: `random` (最難模式下的終極解決方案)
- **執行腳本**: `python rainbow_dqn.py`

---

## 🛠️ 安裝與環境設定

請確保已安裝以下 Python 套件：

```bash
pip install torch numpy pytorch-lightning
```

---

## 📂 檔案結構說明

- `GridBoard.py`: 底層網格邏輯與座標運算。
- `Gridworld.py`: 強化學習環境主體。
- `test_env.py`: 環境初始化與模式測試腳本。
- `*.pth`: 各演算法訓練完成後儲存的模型權重。
- `README.md`: 專案說明文件。

---

## 📈 訓練觀察建議

- 在 **Static 模式** 下，Naive DQN 應能快速收斂。
- 在 **Player 模式** 下，Dueling DQN 通常比基礎 DQN 更具適應力。
- 在 **Random 模式** 下，觀察 `lightning_dqn.py` 中學習率 (LR) 隨時間下降的過程，以及 `rainbow_dqn.py` 透過 PER 對稀有成功經驗的學習效果。

---
*本專案為深度強化學習課程作業實作 (HW3)。*
