# Tic-Tac-Toe ANN — Minimax + Reinforcement Learning

A Deep Q-Network that learns to play Tic-Tac-Toe from rewards only — no supervised move labels. It is trained against a mix of a perfect Minimax opponent and weaker baselines, then plays you in a Pygame interface.

<p align="center">
  <img src="docs/demo.gif" alt="demo" width="420">
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

---

## Results

Evaluated greedily (epsilon = 0) over 5,000 games against the same opponent mix used in training. The ANN always plays O; opponents always play X and open the game.

| Opponent    | Share    | Win       | Draw      | Loss     |
|-------------|----------|-----------|-----------|----------|
| Minimax     | 60%      | 0.0%      | 100.0%    | 0.0%     |
| Rule-based  | 20%      | 0.0%      | 100.0%    | 0.0%     |
| Blunder     | 15%      | 41.1%     | 58.9%     | 0.0%     |
| Random      | 5%       | 79.6%     | 8.4%      | 12.0%    |
| **Overall** | **100%** | **10.1%** | **89.3%** | **0.6%** |

The headline numbers are the Minimax and rule-based rows: **the agent never loses to either**, since both move first and cannot be beaten. The 12% loss rate against Random is the one honest weakness — the network has a small residual gap in basic tactics that the blunder and Minimax opponents never punish, so it is not strongly penalized during training.

Reproduce with:

```bash
python evaluate.py --games 5000 --seed 42
```

---

## How it works

The board is a length-9 vector with `X = -1`, `O = +1`, empty = `0`. The network is a small MLP (9 → 32 → 32 → 9) that outputs one Q-value per cell. It learns via standard DQN: replay buffer, target network, epsilon-greedy exploration, and a masked max over legal next actions in the bootstrapped target.

Minimax is used only as an **opponent**, never as a source of target move labels. The agent learns exclusively from observed rewards and state transitions.

### Reward design

- Win: `+1`, loss: `-1`, draw: `0`.
- **Fork bonus: `+0.1`** for a move that creates two simultaneous winning threats with no immediate threat from the opponent. A fork guarantees a win on the next turn, so this signal is terminal-correct two bootstraps early — well before the `+1` propagates back.

### Training opponent mix

| Opponent    | Weight | Why it exists |
|-------------|--------|---------------|
| Minimax     | 60%    | Provides optimal pressure; forces the agent to learn correct defense. |
| Rule-based  | 20%    | Wins and blocks, then prefers center → corners → edges. |
| Blunder     | 15%    | Skips its win/block checks 40% of the time, which lets the ANN create forks. |
| Random      | 5%     | Prevents overfitting to a single opponent's style. |

The blunder opponent is the key to learning offense: against perfect play you can only ever draw, so forks only become reachable (and rewardable) when the opponent occasionally misses a block.

---

## Install and run

Use Python 3.11 for the broadest TensorFlow compatibility.

```bash
git clone https://github.com/ahmadsotoude/TicTacToe-RL.git
cd TicTacToe-RL
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

Windows users: replace the `source` line with `.venv\Scripts\activate`.

### Play against the model

`python main.py` opens a Pygame window where you play against the trained network. The ANN uses its current greedy policy and **continues to learn from the outcome of each game**, so your matches gradually shape it. Press `R` to play again, `Esc` to exit.

Who goes first and which symbol each side plays are randomized per game.

### Automated training

```bash
python train.py --games 30000
```

Runs the full 60/20/15/5 opponent mix with epsilon decaying to `EPSILON_MIN` over `--epsilon-decay-games`. Progress is printed every 500 games, per-opponent W/D/L included.

Useful flags:

```bash
python train.py --games 50000 --epsilon-decay-games 20000 --save-every 500
python train.py --fresh --games 30000   # ignore existing checkpoint, start from random weights
```

### Evaluation

```bash
python evaluate.py --games 5000 --seed 42
```

Reports overall and per-opponent W/D/L against the training distribution. Use `--seed` for reproducible runs when comparing checkpoints.

---

## Project layout

| File | Purpose |
|------|---------|
| `main.py` | Pygame interface and human-in-the-loop play. |
| `agent.py` | DQN: network, replay buffer, target network, persistence. |
| `game_logic.py` | Rules, win detection, perfect Minimax search, fork detection. |
| `train.py` | Automated training loop against the opponent mix. |
| `evaluate.py` | Greedy evaluation against the same mix. |
| `docs/demo.gif` | Demo of the Pygame interface. |

---

## Checkpoints

The trained network is saved to:

- `minimax_agent.weights.h5` — ~23 KB
- `minimax_training_state.json` — ~1 KB (epsilon, games played, training steps)

Both are small enough to commit directly; no Git LFS required.

This project intentionally does **not** overwrite the previous project's `tic_tac_toe.weights.h5` / `training_state.json`. Keep those files if you want to compare architectures.

**Note:** the replay buffer and optimizer state are held in memory and are not persisted. Restarting training resumes from the saved weights, epsilon, and counters, but the buffer starts empty.

---

## Limitations

- Against perfect Minimax as X, the agent can only draw. A 0% loss rate is the target, not a win rate.
- The 12% loss rate against Random at evaluation time shows the network still has gaps in basic tactical defense. More training or a higher random weight would close it, at the cost of slower Minimax convergence.
- The blunder opponent is synthetic. Its 40% skip rate is a hyperparameter chosen empirically to expose forks often enough for the reward signal to propagate; it is not calibrated to any human data.
- Evaluation is greedy (epsilon = 0). Training-time performance will be slightly worse while epsilon is still decaying.

---

## License

MIT. See [LICENSE](LICENSE).

---

## References

- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015 — the DQN algorithm this project implements.
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed. — background on Q-learning and bootstrapping.