# Reinforcement Learning-Based Intelligent Walker Agent
## For Advanced Cliff-Walking Tasks

A multi-agent reinforcement learning project built on a custom multi-level Cliff Walking environment. Three research questions are investigated across three team members.

---

## Environment

A custom 11×8 grid environment with four levels of increasing complexity:

| Level | Features |
|-------|---------|
| 1 | Static cliffs, basic navigation |
| 2 | Buttons and bridges (interactive mechanisms) |
| 3 | Dynamic cliffs (terrain changes every 5 steps) |
| 4 | Adversarial enemies |

---

## Dependencies

### Python == 3.13

```bash
pip install pygame gymnasium tqdm matplotlib numpy pandas
```

For GPU training (recommended):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

For CPU only:
```bash
pip install torch torchvision torchaudio
```

---

## Project Structure

```
Reinforcement-Learning-Gaming-Project/
├── skyol_dqn_base/                     # DQN base implementation (Kaiyuan)
│   ├── saved/advanced_dqn_all_Level/   # Trained model checkpoints
│   ├── img/                            # Environment rendering assets
│   ├── DQN_CNN.py                      # DQN training
│   ├── DQN_test.py                     # DQN testing
│   ├── cliff_env_update.py             # Environment
│   ├── net.py                          # CNN network definition
│   ├── common.py                       # Replay memory
│   ├── config.py                       # Hyperparameters
│   └── utils.py                        # Epsilon, random seed utilities
├── skyol_dqn_multipleAgent/            # Multi-agent DQN (Kaiyuan)
│   ├── img/                            # Environment rendering assets
│   ├── DQN_CNN_enemy.py                # Co-evolutionary training
│   ├── DQN_test_enemy_player.py        # Multi-agent testing
│   ├── cliff_env_mutipleAgent.py       # Multi-agent environment
│   ├── common.py
│   ├── config.py
│   ├── net.py
│   └── utils.py
├── Jiachen/                            # Algorithm comparison Q1 (Jiachen)
│   ├── cliff_env_update.py             # Fixed start/goal environment (PPO + DQN)
│   ├── cliff_env_train2.py             # Randomised start/goal environment (DDQN+PER)
│   ├── img/                            # Environment rendering assets
│   ├── ddqn_per/                       # DDQN+PER implementation
│   │   ├── ddqn_per_fixed.py           # Training script for fixed start/goal env
│   │   ├── ddqn_per_random.py          # Training script for randomised start/goal env
│   │   ├── episode=00404000,avg_reward=311.746.pt # Trained model for fixed env
│   │   ├── episode=00512000,avg_reward=274.800.pt # Trained model for random env
│   │   ├── ddqn_per_test_fixed.py     # Test script for fixed env
│   └── └── ddqn_per_test_random.py     # Test script for random env
│  
├── Xiaoyue/                            # Generalisation experiments Q2 (Xiaoyue)
│   ├── agent.pt                                # Pretrained model weights
│   ├── cliff_env.py                            # Main environment implementation
│   ├── cliff_env _test3_ablation.py            # Ablation experiment environment
│   ├── cliff_env_test2_mirrorhorizontal.py     # Horizontal mirror test environment
│   ├── cliff_env_train_random end.py           # Randomized end-position environment
│   ├── DQN_CNN.py                              # DQN training script
│   ├── DQN_test.py                             # Standard evaluation script
│   ├── DQN_test1_dynamic cliff.py              # Dynamic cliff evaluation
│   ├── DQN_test2_mirrorhorizontal.py           # Generalization evaluation
│   ├── common.py                               # Replay memory utilities
│   ├── net.py                                  # CNN / MLP network definitions
│   ├── utils.py                                # Utility functions
│   └── img/                                    # Environment image assets
└── README.md
```

---

## Quick Start — Q1: Algorithm Comparison (Jiachen)

### DDQN+PER Training (Fixed Environment)

```bash
cd Jiachen/ddqn_per
python ddqn_per_fixed.py --device cpu
# GPU recommended:
python ddqn_per_fixed.py --device cuda
# (~8 hours on RTX 3090, 400000 episodes)
```

### DDQN+PER Training (Randomised Environment)

```bash
cd Jiachen/ddqn_per
python ddqn_per_random.py --device cpu
# GPU recommended:
python ddqn_per_random.py --device cuda
# (~16 hours on RTX 3090, 512,000 episodes)
```

TensorBoard logs saved to `ddqn_per/runs/`.

### DDQN+PER Testing (Fixed Environment)

```bash
cd Jiachen
python ddqn_per/ddqn_per_test_fixed.py
```

### DDQN+PER Testing (Randomised Environment)

```bash
cd Jiachen
python ddqn_per/ddqn_per_test_random.py
```

---

## Quick Start — Q2: Generalisation (Xiaoyue)

### Test1：Dynamic Cliff Interval

```bash
cd Xiaoyue Hu
python DQN_test1_dynamic cliff.py
```

### Test2：

```bash
cd Xiaoyue Hu
python DQN_test2_mirrorhorizontal.py
```

### Test3：Ablation

```bash
cd Xiaoyue Hu
python DQN_test3_ablation.py
```



---

## Quick Start — Q3: Single Player DQN (Kaiyuan)

```bash
cd skyol_dqn_base
python DQN_CNN.py --device cuda
# (~18 hours on A5000 GPU, ~30 hours on CPU)
```

Testing:
```bash
python DQN_test.py
# (replace model path in script with your trained checkpoint)
```

### Multi-Agent DQN

```bash
cd skyol_dqn_multipleAgent
python DQN_CNN_enemy.py --device cuda
# (~23 hours on A5000 GPU, ~40 hours on CPU)
```

Testing:
```bash
python DQN_test_enemy_player.py
# (replace both agent paths in script with your trained checkpoints)
```

---

## Results Summary

### Q1 — Algorithm Comparison

| Algorithm | Environment | Episodes | L1 | L2 | L3 | L4 |
|-----------|------------|---------|----|----|----|----|
| PPO (×4 configs) | Fixed | 100k each | 0% | — | — | — |
| DQN | Fixed | 315k | 100% | 100% | 100% | 98% |
| DDQN+PER | Fixed | 404k | 100% | 100% | 100% | 98% |
| DDQN+PER | Randomised | 512k | 100% | 100% | 100% | 100% |

// TODO！！

### Q3 — Multi-Agent

| Player | Enemy | # Enemies | Success Rate |
|--------|-------|-----------|-------------|
| Basic | Random | 1 | 100% |
| Basic | Expert | 1 | 35% |
| Expert | Expert | 1 | 77% |
| Expert | Expert | 2 | 60% |
