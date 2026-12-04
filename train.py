"""Automated DQN training against Minimax, rule-based, blunder, and random opponents.

ANN is always O and learns from game outcomes using DQN.
Opponent distribution: 60% Minimax, 20% rule-based, 15% blunder, 5% random.
The blunder opponent skips its tactical win/block checks some fraction of the
time, which lets the ANN create forks (two simultaneous winning threats).
A small fork-shaped reward bonus (FORK_REWARD) makes those positions visible
to Q-learning two moves before the eventual terminal +1.
"""
import argparse
import random
import time
from collections import Counter

from agent import EPSILON_MIN, DQNAgent
from game_logic import (
    has_winning_fork,
    legal_moves,
    minimax_move,
    winner,
)

OPPONENT_WEIGHTS = {
    "minimax": 60,
    "rule":    20,
    "blunder": 15,
    "random":   5,
}

# Immediate reward for a move that creates a fork. Must stay below
# (1 - gamma^2) so a direct terminal win (reward 1.0) still has a higher
# target than a fork that bootstraps to a win two steps away.
FORK_REWARD = 0.1

# Per-move probability that the blunder opponent skips its win/block checks.
BLUNDER_CHANCE = 0.4


def winning_move(board, player):
    """Return a move that immediately wins for player, or None."""
    for move in legal_moves(board):
        candidate = board.copy()
        candidate[move] = player
        if winner(candidate) == player:
            return move
    return None


def random_move(board):
    moves = legal_moves(board)
    if not moves:
        raise ValueError("No legal moves available.")
    return random.choice(moves)


def _positional_or_tactical(board, check_tactics):
    """Win, block (if check_tactics), center, corners, then edges."""
    moves = legal_moves(board)
    if not moves:
        raise ValueError("No legal moves available.")

    if check_tactics:
        move = winning_move(board, player=-1)  # X takes a win.
        if move is not None:
            return move
        move = winning_move(board, player=1)   # X blocks ANN's immediate win.
        if move is not None:
            return move

    if 4 in moves:
        return 4

    corners = [move for move in (0, 2, 6, 8) if move in moves]
    if corners:
        return random.choice(corners)

    edges = [move for move in (1, 3, 5, 7) if move in moves]
    if edges:
        return random.choice(edges)

    return random.choice(moves)


def rule_based_move(board):
    """Full rule-based opponent: always checks for wins and blocks."""
    return _positional_or_tactical(board, check_tactics=True)


def blunder_move(board):
    """Rule-based, but skips tactical win/block checks some fraction of the time.

    Missed blocks by X are what allow the ANN (O) to create forks.
    """
    return _positional_or_tactical(
        board, check_tactics=random.random() >= BLUNDER_CHANCE
    )


def choose_opponent(game_number, schedule):
    """Choose an opponent using shuffled blocks with the requested proportions."""
    if not schedule:
        for name, weight in OPPONENT_WEIGHTS.items():
            schedule.extend([name] * weight)
        random.shuffle(schedule)
    return schedule.pop()


def opponent_action(board, opponent):
    if opponent == "minimax":
        return minimax_move(board, player=-1)
    if opponent == "rule":
        return rule_based_move(board)
    if opponent == "blunder":
        return blunder_move(board)
    if opponent == "random":
        return random_move(board)
    raise ValueError(f"Unknown opponent: {opponent}")


def play_training_game(agent, opponent):
    """Play one game; return ANN outcome: win, draw, or loss."""
    board = [0] * 9

    # Opponent X always opens. ANN is always O.
    board[opponent_action(board, opponent)] = -1

    while True:
        state = agent.encode(board)
        action = agent.choose_action(state, legal_moves(board), explore=True)
        board[action] = 1

        if winner(board) == 1:
            agent.remember(state, action, 1.0, done=True)
            agent.learn_from_experience()
            return "win"

        if not legal_moves(board):
            agent.remember(state, action, 0.0, done=True)
            agent.learn_from_experience()
            return "draw"

        # Reward shaping for forks: checked immediately after the ANN's move,
        # before the opponent replies. A true fork here guarantees a win on
        # the ANN's next turn, so it is a legitimate positive signal even
        # though the terminal +1 is still two bootstraps away.
        fork_bonus = FORK_REWARD if has_winning_fork(board, 1) else 0.0

        board[opponent_action(board, opponent)] = -1

        if winner(board) == -1:
            agent.remember(state, action, -1.0, done=True)
            agent.learn_from_experience()
            return "loss"

        if not legal_moves(board):
            agent.remember(state, action, 0.0, done=True)
            agent.learn_from_experience()
            return "draw"

        # The next state is the board at the ANN's next decision point,
        # after the opponent has made its response.
        agent.remember(
            state,
            action,
            fork_bonus,
            agent.encode(board),
            legal_moves(board),
            False,
        )
        agent.learn_from_experience()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=30000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--epsilon-decay-games", type=int, default=5000)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start with randomly initialized weights; do not load existing weights/state.",
    )
    args = parser.parse_args()

    if args.games < 1 or args.save_every < 1 or args.epsilon_decay_games < 1:
        parser.error("games, save-every and epsilon-decay-games must be positive")

    agent = DQNAgent(load=not args.fresh)
    start = time.time()
    totals = Counter()
    recent = Counter()
    by_opponent = {name: Counter() for name in OPPONENT_WEIGHTS}
    recent_by_opponent = {name: Counter() for name in OPPONENT_WEIGHTS}
    schedule = []

    print(
        f"Training for {args.games:,} games | "
        "Minimax 60% | Rule-based 20% | Blunder 15% | Random 5%"
    )
    print("ANN=O; opponents=X. DQN learns only from rewards, not move labels.")
    print(
        f"Fork reward: +{FORK_REWARD} for moves that create 2+ threats with no "
        f"opposing threat. Blunder rate: {BLUNDER_CHANCE:.0%} per move."
    )
    if args.fresh:
        print("Fresh training: existing weights and training state were ignored.")
    else:
        print("Resume mode: existing weights and training state will be loaded if present.")

    for game in range(1, args.games + 1):
        opponent = choose_opponent(game, schedule)

        progress = min(
            1.0,
            (game - 1) / max(1, args.epsilon_decay_games - 1),
        )
        agent.epsilon = 1.0 + progress * (EPSILON_MIN - 1.0)

        result = play_training_game(agent, opponent)
        totals[result] += 1
        recent[result] += 1
        by_opponent[opponent][result] += 1
        recent_by_opponent[opponent][result] += 1
        agent.games_played += 1

        if game % args.save_every == 0 or game == args.games:
            agent.save()

        if game % 500 == 0 or game == args.games:
            n = sum(recent.values())
            total = sum(totals.values())
            recent_wdl = (
                f"{recent['win']/n:.1%}/"
                f"{recent['draw']/n:.1%}/"
                f"{recent['loss']/n:.1%}"
            )
            overall_wdl = (
                f"{totals['win']/total:.1%}/"
                f"{totals['draw']/total:.1%}/"
                f"{totals['loss']/total:.1%}"
            )
            print(
                f"{game:>7,}/{args.games:,} | "
                f"recent W/D/L {recent_wdl} | overall {overall_wdl} | "
                f"epsilon {agent.epsilon:.3f} | {time.time()-start:.0f}s"
            )
            for name in ("minimax", "rule", "blunder", "random"):
                counts = recent_by_opponent[name]
                count = sum(counts.values())
                if count:
                    print(
                        f"    {name:8s}: "
                        f"{counts['win']/count:.1%}/"
                        f"{counts['draw']/count:.1%}/"
                        f"{counts['loss']/count:.1%} "
                        f"({count} games)"
                    )
            recent = Counter()
            recent_by_opponent = {name: Counter() for name in OPPONENT_WEIGHTS}

    agent.save()
    print("Training complete. Run your existing main.py to play, if included in your project.")


if __name__ == "__main__":
    main()