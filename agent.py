"""DQN agent used for both human-guided and automated reinforcement learning."""
import json
import os
import random
from pathlib import Path

import numpy as np

# Must be set BEFORE tensorflow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import tensorflow as tf

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass  # TF already initialized; the env vars above still apply.

MODEL_FILE = Path("minimax_agent.weights.h5")
STATE_FILE = Path("minimax_training_state.json")

GAMMA = 0.95
LEARNING_RATE = 0.001
BATCH_SIZE = 128
REPLAY_CAPACITY = 20_000
TRAIN_STEPS_PER_EXPERIENCE = 1
TARGET_UPDATE_EVERY = 300
EPSILON_START = 1.0
EPSILON_MIN = 0.05


class DQNAgent:
    """Board encoding: X=-1, O=+1, empty=0. Outputs one Q-value per cell."""

    def __init__(self, load=True):
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.target_model.set_weights(self.model.get_weights())
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

        # List-based replay with a ring pointer: random.sample is O(k) here
        # rather than O(k * capacity) as it would be on a deque.
        self.memory = []
        self._memory_pos = 0

        self.epsilon = EPSILON_START
        self.games_played = 0
        self.training_steps = 0

        if load and MODEL_FILE.exists():
            self.model.load_weights(MODEL_FILE)
            self.target_model.set_weights(self.model.get_weights())
            print(f"Loaded {MODEL_FILE}")
        if load and STATE_FILE.exists():
            try:
                saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                self.epsilon = float(saved.get("epsilon", EPSILON_START))
                self.games_played = int(saved.get("games_played", 0))
                self.training_steps = int(saved.get("training_steps", 0))
            except (OSError, ValueError, json.JSONDecodeError):
                print("Could not read training state; using defaults.")

    @staticmethod
    def _build_model():
        return tf.keras.Sequential([
            tf.keras.layers.Input(shape=(9,)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(9, activation="linear"),
        ])

    @staticmethod
    def encode(board):
        return np.asarray(board, dtype=np.float32)

    def q_values(self, state):
        return self.model(self.encode(state)[None, :], training=False).numpy()[0]

    def choose_action(self, state, legal_actions, explore=True):
        if not legal_actions:
            raise ValueError("No legal actions available.")
        if explore and random.random() < self.epsilon:
            return random.choice(legal_actions)
        values = self.q_values(state)
        return max(legal_actions, key=lambda action: values[action])

    def remember(self, state, action, reward, next_state=None, next_legal=None, done=True):
        item = (
            self.encode(state), int(action), float(reward),
            None if next_state is None else self.encode(next_state),
            [] if next_legal is None else list(next_legal), bool(done),
        )
        if len(self.memory) < REPLAY_CAPACITY:
            self.memory.append(item)
        else:
            self.memory[self._memory_pos] = item
            self._memory_pos = (self._memory_pos + 1) % REPLAY_CAPACITY

    @tf.function
    def _train_step_tf(self, states, actions, rewards,
                       next_states, next_legal_mask, bootstrap_mask):
        next_q = self.target_model(next_states, training=False)
        masked = next_q * next_legal_mask + (1.0 - next_legal_mask) * -1e9
        max_next_q = tf.reduce_max(masked, axis=1)
        targets = rewards + GAMMA * bootstrap_mask * max_next_q

        with tf.GradientTape() as tape:
            all_q = self.model(states, training=True)
            batch_indices = tf.range(tf.shape(states)[0], dtype=tf.int32)
            indices = tf.stack([batch_indices, actions], axis=1)
            selected = tf.gather_nd(all_q, indices)
            loss = tf.reduce_mean(tf.square(targets - selected))

        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        return loss

    def train_step(self):
        if len(self.memory) < BATCH_SIZE:
            return None
        batch = random.sample(self.memory, BATCH_SIZE)

        states = np.stack([x[0] for x in batch]).astype(np.float32)
        actions = np.asarray([x[1] for x in batch], dtype=np.int32)
        rewards = np.asarray([x[2] for x in batch], dtype=np.float32)

        next_states = np.zeros((BATCH_SIZE, 9), dtype=np.float32)
        next_legal_mask = np.zeros((BATCH_SIZE, 9), dtype=np.float32)
        bootstrap_mask = np.zeros((BATCH_SIZE,), dtype=np.float32)

        for i, item in enumerate(batch):
            ns, nl, done = item[3], item[4], item[5]
            if not done and ns is not None and nl:
                next_states[i] = ns
                for a in nl:
                    next_legal_mask[i, a] = 1.0
                bootstrap_mask[i] = 1.0

        loss = self._train_step_tf(
            tf.convert_to_tensor(states),
            tf.convert_to_tensor(actions),
            tf.convert_to_tensor(rewards),
            tf.convert_to_tensor(next_states),
            tf.convert_to_tensor(next_legal_mask),
            tf.convert_to_tensor(bootstrap_mask),
        )

        self.training_steps += 1
        if self.training_steps % TARGET_UPDATE_EVERY == 0:
            self.target_model.set_weights(self.model.get_weights())
        return float(loss.numpy())

    def learn_from_experience(self):
        losses = [self.train_step() for _ in range(TRAIN_STEPS_PER_EXPERIENCE)]
        valid = [x for x in losses if x is not None]
        return sum(valid) / len(valid) if valid else None

    def save(self):
        self.model.save_weights(MODEL_FILE)
        STATE_FILE.write_text(json.dumps({
            "epsilon": self.epsilon,
            "games_played": self.games_played,
            "training_steps": self.training_steps,
        }, indent=2), encoding="utf-8")

    def finish_game(self, save=True):
        self.games_played += 1
        if save:
            self.save()