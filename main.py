"""Pygame Tic-Tac-Toe: play against the model, which keeps learning from your games."""
import random

import pygame

from agent import DQNAgent
from game_logic import legal_moves, winner

WIDTH, HEIGHT = 620, 720
BOARD_SIZE = 480
CELL = BOARD_SIZE // 3
BOARD_X = (WIDTH - BOARD_SIZE) // 2
BOARD_Y = 145
BG = (24, 29, 39)
PANEL = (37, 45, 59)
TEXT = (238, 242, 247)
MUTED = (170, 181, 196)
X_COLOR = (245, 112, 112)
O_COLOR = (100, 205, 160)

FORK_REWARD = 0.1


class TicTacToeApp:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Tic-Tac-Toe — Play & Learn")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.title_font = pygame.font.SysFont("arial", 34, bold=True)
        self.font = pygame.font.SysFont("arial", 25)
        self.small = pygame.font.SysFont("arial", 18)
        self.agent = DQNAgent(load=True)
        self.running = True
        self.reset_game()

    @staticmethod
    def agent_view(board, agent_side):
        """Encode the board from the agent's perspective: agent's pieces are always +1."""
        if agent_side == 1:
            return list(board)
        return [-v for v in board]

    def reset_game(self):
        self.board = [0] * 9
        self.pending = None
        self.game_over = False
        # Randomize who goes first each game.
        self.agent_side = random.choice([-1, 1])
        if self.agent_side == -1:
            self.message = "ANN plays X and goes first. You are O."
            self.agent_make_move()
        else:
            self.message = "You are X and go first. ANN plays O."

    def save_terminal_experience(self, reward):
        """Store the last pending agent move as a terminal transition and learn from it."""
        if self.pending is not None:
            state, action, _fork_bonus = self.pending
            self.agent.remember(state, action, reward, done=True)
            self.agent.learn_from_experience()
            self.pending = None

    def finish_game(self, message):
        self.game_over = True
        self.message = message + " Press R to play again or ESC to exit."
        self.agent.finish_game(save=True)

    def agent_make_move(self):
        """Agent plays one move as self.agent_side. Handles terminal + pending."""
        state = self.agent.encode(self.agent_view(self.board, self.agent_side))
        action = self.agent.choose_action(state, legal_moves(self.board), explore=False)
        self.board[action] = self.agent_side

        if winner(self.board) == self.agent_side:
            self.agent.remember(state, action, 1.0, done=True)
            self.agent.learn_from_experience()
            self.finish_game("ANN wins.")
            return
        if not legal_moves(self.board):
            self.agent.remember(state, action, 0.0, done=True)
            self.agent.learn_from_experience()
            self.finish_game("Draw.")
            return

        # Store the move as pending: its reward depends on the human's reply.
        from game_logic import has_winning_fork
        fork_bonus = FORK_REWARD if has_winning_fork(self.board, self.agent_side) else 0.0
        self.pending = (state, action, fork_bonus)

        label = "X" if self.agent_side == -1 else "O"
        if fork_bonus:
            self.message = f"ANN played {label} and created a fork! Your turn."
        else:
            self.message = f"ANN played {label}. Your turn."

    def human_move(self, cell):
        human_side = -self.agent_side
        self.board[cell] = human_side

        if winner(self.board) == human_side:
            self.save_terminal_experience(-1.0)
            self.finish_game("You win. The ANN receives a negative reward.")
            return
        if not legal_moves(self.board):
            self.save_terminal_experience(0.0)
            self.finish_game("Draw.")
            return

        # The human's reply gives the pending agent move its non-terminal reward
        # and next state; store and learn from it.
        if self.pending is not None:
            state, action, fork_bonus = self.pending
            next_state = self.agent.encode(self.agent_view(self.board, self.agent_side))
            self.agent.remember(
                state, action, fork_bonus,
                next_state, legal_moves(self.board), False,
            )
            self.agent.learn_from_experience()
            self.pending = None

        self.agent_make_move()

    def click_cell(self, cell):
        if self.game_over or self.board[cell] != 0:
            return
        self.human_move(cell)

    def draw_text(self, text, x, y, font=None, color=TEXT, center=False):
        surf = (font or self.font).render(text, True, color)
        rect = surf.get_rect()
        if center:
            rect.center = (x, y)
        else:
            rect.topleft = (x, y)
        self.screen.blit(surf, rect)

    def draw_game(self):
        self.screen.fill(BG)
        self.draw_text("Play against the model", WIDTH // 2, 45, self.title_font, center=True)
        self.draw_text(self.message, WIDTH // 2, 96, self.small, MUTED, center=True)
        pygame.draw.rect(self.screen, PANEL, (BOARD_X, BOARD_Y, BOARD_SIZE, BOARD_SIZE), border_radius=8)

        for i in range(1, 3):
            pygame.draw.line(self.screen, (105, 118, 136), (BOARD_X + i * CELL, BOARD_Y), (BOARD_X + i * CELL, BOARD_Y + BOARD_SIZE), 5)
            pygame.draw.line(self.screen, (105, 118, 136), (BOARD_X, BOARD_Y + i * CELL), (BOARD_X + BOARD_SIZE, BOARD_Y + i * CELL), 5)

        for index, value in enumerate(self.board):
            if not value:
                continue
            row, col = divmod(index, 3)
            cx = BOARD_X + col * CELL + CELL // 2
            cy = BOARD_Y + row * CELL + CELL // 2
            if value == -1:
                pygame.draw.line(self.screen, X_COLOR, (cx - 48, cy - 48), (cx + 48, cy + 48), 13)
                pygame.draw.line(self.screen, X_COLOR, (cx + 48, cy - 48), (cx - 48, cy + 48), 13)
            else:
                pygame.draw.circle(self.screen, O_COLOR, (cx, cy), 52, 13)

        if self.agent_side == -1:
            self.draw_text("You = O   |   ANN = X (goes first)", WIDTH // 2, 650, self.small, MUTED, center=True)
        else:
            self.draw_text("You = X   |   ANN = O", WIDTH // 2, 650, self.small, MUTED, center=True)

        # Two annotations at the bottom.
        self.draw_text("R: to play again    |    ESC: to exit", WIDTH // 2, 690, self.small, MUTED, center=True)

    def handle_click(self, pos):
        if BOARD_X <= pos[0] < BOARD_X + BOARD_SIZE and BOARD_Y <= pos[1] < BOARD_Y + BOARD_SIZE:
            col = (pos[0] - BOARD_X) // CELL
            row = (pos[1] - BOARD_Y) // CELL
            self.click_cell(int(row * 3 + col))

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_r:
                        self.reset_game()
            self.draw_game()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()


if __name__ == "__main__":
    TicTacToeApp().run()