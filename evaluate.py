"""Evaluate the saved ANN as O against the same opponent mix used in training.

Opponent distribution mirrors train.py:
    60% Minimax, 20% rule-based, 15% blunder, 5% random.

The ANN is always O; opponents are always X and open the game.
"""

import argparse
import random
from collections import Counter

from agent import DQNAgent
from game_logic import legal_moves, winner

# Reuse the exact opponent definitions from train.py so evaluation is
# directly comparable to the training mix.
from train import (
    OPPONENT_WEIGHTS,
    choose_opponent,
    opponent_action,
)


def play(agent, opponent):
    """Play one evaluation game; return 'win', 'draw', or 'loss' for the ANN."""
    board = [0] * 9

    # Opponent X always opens. ANN is always O.
    board[opponent_action(board, opponent)] = -1

    while True:
        action = agent.choose_action(
            agent.encode(board), legal_moves(board), explore=False
        )
        board[action] = 1
        if winner(board) == 1:
            return "win"
        if not legal_moves(board):
            return "draw"

        board[opponent_action(board, opponent)] = -1
        if winner(board) == -1:
            return "loss"
        if not legal_moves(board):
            return "draw"


def fmt(counts):
    n = sum(counts.values())
    if n == 0:
        return "n/a"
    return (
        f"{counts['win']/n:6.1%}/"
        f"{counts['draw']/n:6.1%}/"
        f"{counts['loss']/n:6.1%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=5000)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible opponent ordering.",
    )
    args = parser.parse_args()

    if args.games < 1:
        parser.error("games must be positive")
    if args.seed is not None:
        random.seed(args.seed)

    agent = DQNAgent(load=True)
    agent.epsilon = 0.0  # Greedy evaluation.

    totals = Counter()
    by_opponent = {name: Counter() for name in OPPONENT_WEIGHTS}
    schedule = []

    print(
        f"Evaluating {args.games:,} games | "
        "Minimax 60% | Rule-based 20% | Blunder 15% | Random 5%"
    )
    print("ANN=O; opponents=X and move first. Greedy policy (epsilon=0).")

    for _ in range(args.games):
        opponent = choose_opponent(0, schedule)
        result = play(agent, opponent)
        totals[result] += 1
        by_opponent[opponent][result] += 1

    print()
    print(f"Overall W/D/L: {fmt(totals)}  (n={sum(totals.values()):,})")
    for name in OPPONENT_WEIGHTS:
        counts = by_opponent[name]
        n = sum(counts.values())
        share = n / args.games
        print(f"  {name:8s}: {fmt(counts)}  " f"(n={n:>5,}, {share:5.1%} of games)")


if __name__ == "__main__":
    main()
