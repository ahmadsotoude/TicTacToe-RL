"""Tic-Tac-Toe rules and perfect Minimax opponent.

Board encoding: X=-1, O=+1, empty=0.
"""
from functools import lru_cache

WIN_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)


def legal_moves(board):
    return [index for index, value in enumerate(board) if value == 0]


def winner(board):
    for a, b, c in WIN_LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0


@lru_cache(maxsize=None)
def _minimax_score(board, player):
    result = winner(board)
    if result == -1:
        return 1  # Minimax/X wins.
    if result == 1:
        return -1  # ANN/O wins.
    moves = legal_moves(board)
    if not moves:
        return 0

    scores = []
    for move in moves:
        next_board = list(board)
        next_board[move] = player
        scores.append(_minimax_score(tuple(next_board), -player))

    return max(scores) if player == -1 else min(scores)


@lru_cache(maxsize=None)
def _minimax_move_cached(board, player):
    moves = legal_moves(board)
    if not moves:
        raise ValueError("No legal moves available.")
    if winner(board):
        raise ValueError("Cannot move after the game has ended.")

    best_score = float("-inf") if player == -1 else float("inf")
    best_moves = []
    for move in moves:
        next_board = list(board)
        next_board[move] = player
        score = _minimax_score(tuple(next_board), -player)
        if (player == -1 and score > best_score) or (player == 1 and score < best_score):
            best_score = score
            best_moves = [move]
        elif score == best_score:
            best_moves.append(move)
    return best_moves[0]


def minimax_move(board, player=-1):
    """Return an optimal move for player (-1=X, +1=O)."""
    return _minimax_move_cached(tuple(board), player)


def board_after_minimax_opening():
    """Return a fresh board with Minimax (X) having made its opening move."""
    board = [0] * 9
    board[minimax_move(board, -1)] = -1
    return board


def count_immediate_threats(board, player):
    """Count cells where placing `player` would create an immediate win.

    A fork is a position where `player` has >=2 such cells: the opponent
    can block at most one, so `player` wins on the following turn.
    """
    count = 0
    for move in legal_moves(board):
        candidate = list(board)
        candidate[move] = player
        if winner(candidate) == player:
            count += 1
    return count


def has_winning_fork(board, player):
    """True if `player` has 2+ immediate winning cells and the opponent has none.

    Call this *after* `player` has just placed a piece, *before* the opponent
    responds. If True, `player` is guaranteed to win on their next turn
    regardless of the opponent's reply.
    """
    return (count_immediate_threats(board, player) >= 2 and
            count_immediate_threats(board, -player) == 0)