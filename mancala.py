from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

try:
    import pygame
except ImportError:  # pragma: no cover - exercised only in headless environments
    pygame = None

if TYPE_CHECKING:
    import pygame as pygame_types

from mancala_agent import HumanPlayer, LeastBeadsAgent, MostBeadsAgent, PlayerController
from mcts_agent import MCTSAgent


class GameRules:
    pits_per_side = 6
    initial_stones = 4
    capture_rule = True
    extra_turn_rule = True


@dataclass(frozen=True)
class State:
    pits: Tuple[int, ...]  # length 14: [P0 pits 0-5, P0 store 6, P1 pits 7-12, P1 store 13]
    player: int  # 0 or 1 (whose turn)


@dataclass(frozen=True)
class MoveTraceStep:
    pits: Tuple[int, ...]
    highlight_pit: Optional[int]


class MancalaGame:
    def __init__(self, rules: GameRules):
        self.rules = rules
        self.state_history: List[State] = [self.initial_state()]
        self.winner: Optional[int] = None  # 0, 1, or None for tie/ongoing
        self.game_over = False
        self.records_dir = Path("game_records")

    def initial_state(self) -> State:
        pits = [self.rules.initial_stones] * 14
        pits[6] = 0
        pits[13] = 0
        return State(pits=tuple(pits), player=0)

    @property
    def state(self) -> State:
        return self.state_history[-1]

    def _is_own_pit(self, pit_index: int, player: int) -> bool:
        if player == 0:
            return 0 <= pit_index <= 5
        return 7 <= pit_index <= 12

    def _store_index(self, player: int) -> int:
        return 6 if player == 0 else 13

    def _opponent_store_index(self, player: int) -> int:
        return 13 if player == 0 else 6

    def _is_valid_pick(self, pit_index: int, state: State) -> bool:
        if state.player == 0 and not (0 <= pit_index <= 5):
            return False
        if state.player == 1 and not (7 <= pit_index <= 12):
            return False
        return state.pits[pit_index] > 0

    def legal_moves(self, state: Optional[State] = None) -> List[int]:
        s = state or self.state
        if s.player == 0:
            return [i for i in range(0, 6) if s.pits[i] > 0]
        return [i for i in range(7, 13) if s.pits[i] > 0]

    def _collect_remaining_if_game_over(self, pits: List[int]) -> bool:
        p0_empty = all(pits[i] == 0 for i in range(0, 6))
        p1_empty = all(pits[i] == 0 for i in range(7, 13))
        if not (p0_empty or p1_empty):
            return False

        p0_remaining = sum(pits[i] for i in range(0, 6))
        p1_remaining = sum(pits[i] for i in range(7, 13))
        for i in range(0, 6):
            pits[i] = 0
        for i in range(7, 13):
            pits[i] = 0
        pits[6] += p0_remaining
        pits[13] += p1_remaining
        return True

    def _simulate_move(
        self,
        state: State,
        pit_index: int,
    ) -> Optional[Tuple[State, bool, List[MoveTraceStep]]]:
        if not self._is_valid_pick(pit_index, state):
            return None

        pits = list(state.pits)
        player = state.player
        store = self._store_index(player)
        opponent_store = self._opponent_store_index(player)
        trace_steps: List[MoveTraceStep] = []

        stones = pits[pit_index]
        pits[pit_index] = 0
        trace_steps.append(MoveTraceStep(pits=tuple(pits), highlight_pit=pit_index))
        idx = pit_index

        while stones > 0:
            idx = (idx + 1) % 14
            if idx == opponent_store:
                continue
            pits[idx] += 1
            stones -= 1
            trace_steps.append(MoveTraceStep(pits=tuple(pits), highlight_pit=idx))

        if (
            self.rules.capture_rule
            and self._is_own_pit(idx, player)
            and pits[idx] == 1
            and pits[12 - idx] > 0
        ):
            captured = pits[12 - idx]
            pits[12 - idx] = 0
            pits[idx] = 0
            pits[store] += captured + 1
            trace_steps.append(MoveTraceStep(pits=tuple(pits), highlight_pit=store))

        ended = self._collect_remaining_if_game_over(pits)
        if ended:
            trace_steps.append(MoveTraceStep(pits=tuple(pits), highlight_pit=None))

        if not ended and self.rules.extra_turn_rule and idx == store:
            next_player = player
        else:
            next_player = 1 - player

        return State(pits=tuple(pits), player=next_player), ended, trace_steps

    def next_state(self, state: State, pit_index: int) -> Optional[Tuple[State, bool]]:
        result = self._simulate_move(state, pit_index)
        if result is None:
            return None
        next_state, ended, _ = result
        return next_state, ended

    def move_trace(self, state: State, pit_index: int) -> Optional[List[MoveTraceStep]]:
        result = self._simulate_move(state, pit_index)
        if result is None:
            return None
        _, _, trace_steps = result
        return trace_steps

    def winner_for_state(self, state: State) -> Optional[int]:
        p0_side_empty = all(state.pits[i] == 0 for i in range(0, 6))
        p1_side_empty = all(state.pits[i] == 0 for i in range(7, 13))
        if not (p0_side_empty or p1_side_empty):
            return None

        if state.pits[6] > state.pits[13]:
            return 0
        if state.pits[13] > state.pits[6]:
            return 1
        return -1

    def is_terminal(self, state: State) -> bool:
        return self.winner_for_state(state) is not None

    def _save_game_record(self) -> None:
        self.records_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        winner = None if self.winner is None else self.winner + 1
        record = {
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "winner": winner,
            "game_over": self.game_over,
            "total_states": len(self.state_history),
            "states": [
                {"player": state.player + 1, "pits": list(state.pits)}
                for state in self.state_history
            ],
        }
        record_path = self.records_dir / f"mancala_game_{timestamp}.json"
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    def apply_move(self, pit_index: int) -> bool:
        """Apply one move from current state and append the resulting State snapshot.
        Returns True when move was legal and applied, False otherwise.
        """
        if self.game_over:
            return False

        result = self.next_state(self.state, pit_index)
        if result is None:
            return False
        next_state, ended = result
        self.state_history.append(next_state)

        if ended:
            self.game_over = True
            winner = self.winner_for_state(next_state)
            if winner == -1:
                self.winner = None
            else:
                self.winner = winner
            self._save_game_record()

        return True

    def reset(self) -> None:
        self.state_history = [self.initial_state()]
        self.winner = None
        self.game_over = False


class MancalaUI:
    BG = (20, 35, 44)
    BOARD = (142, 102, 72)
    PIT = (224, 193, 145)
    PIT_HOVER = (242, 214, 165)
    TEXT = (248, 243, 232)
    DISABLED = (132, 120, 108)
    MENU_PANEL = (35, 58, 70)
    MENU_OPTION = (191, 151, 109)
    MENU_OPTION_HOVER = (219, 180, 135)
    HIGHLIGHT = (246, 219, 92)
    SLIDER_TRACK = (78, 96, 103)
    SLIDER_FILL = (231, 186, 98)
    SLIDER_KNOB = (248, 243, 232)

    def __init__(self, game: MancalaGame):
        if pygame is None:
            raise ImportError("pygame is required to run the Mancala UI.")
        pygame.init()
        pygame.display.set_caption("Mancala")
        self.game = game
        self.width, self.height = 980, 560
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 26)
        self.small_font = pygame.font.SysFont("consolas", 20)
        self.players = self._choose_players()

        self.pit_centers = self._build_pit_centers()
        self.pit_radius = 46
        self.store_rects = {
            13: pygame.Rect(40, 95, 110, 330),  # top player's store on the left
            6: pygame.Rect(830, 95, 110, 330),  # bottom player's store on the right
        }
        self.slider_rect = pygame.Rect(640, 530, 220, 10)
        self.slider_knob_radius = 12
        self.min_animation_delay_ms = 80
        self.max_animation_delay_ms = 900
        self.animation_speed_value = 0.45
        self.slider_dragging = False
        self.animating_move = False
        self.animation_steps: List[MoveTraceStep] = []
        self.animation_step_index = 0
        self.animation_elapsed_ms = 0.0
        self.pending_move: Optional[int] = None
        self.pending_player: Optional[int] = None
        self.display_pits = self.game.state.pits
        self.highlight_pit: Optional[int] = None

    def _choose_players(self) -> Tuple[PlayerController, PlayerController]:
        options = [
            ("Most beads agent", MostBeadsAgent()),
            ("Least beads agent", LeastBeadsAgent()),
            ("MCTS agent", MCTSAgent(iterations=5000)),
        ]
        self.width, self.height = 980, 560
        self.screen = pygame.display.set_mode((self.width, self.height))
        title_font = pygame.font.SysFont("consolas", 36)
        option_font = pygame.font.SysFont("consolas", 24)
        option_rects = [
            pygame.Rect(290, 220 + index * 85, 400, 60)
            for index in range(len(options))
        ]

        while True:
            mouse_pos = pygame.mouse.get_pos()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for index, rect in enumerate(option_rects):
                        if rect.collidepoint(event.pos):
                            return (HumanPlayer(), options[index][1])

            self.screen.fill(self.BG)
            panel_rect = pygame.Rect(180, 70, 620, 390)
            pygame.draw.rect(self.screen, self.MENU_PANEL, panel_rect, border_radius=24)
            title_surface = title_font.render("Choose Your Opponent", True, self.TEXT)
            subtitle_surface = option_font.render("You play as the bottom side.", True, self.TEXT)
            self.screen.blit(title_surface, title_surface.get_rect(center=(490, 130)))
            self.screen.blit(subtitle_surface, subtitle_surface.get_rect(center=(490, 170)))

            for index, (label, _) in enumerate(options):
                rect = option_rects[index]
                color = self.MENU_OPTION_HOVER if rect.collidepoint(mouse_pos) else self.MENU_OPTION
                pygame.draw.rect(self.screen, color, rect, border_radius=18)
                option_surface = option_font.render(label, True, self.BG)
                self.screen.blit(option_surface, option_surface.get_rect(center=rect.center))

            pygame.display.flip()
            self.clock.tick(60)

    def _build_pit_centers(self) -> dict[int, Tuple[int, int]]:
        centers: dict[int, Tuple[int, int]] = {}
        x0, gap = 205, 102
        y_top, y_bottom = 175, 345

        # Player 1 side (top): indices 12..7 left->right
        for col in range(6):
            centers[12 - col] = (x0 + col * gap, y_top)

        # Player 0 side (bottom): indices 0..5 left->right
        for col in range(6):
            centers[col] = (x0 + col * gap, y_bottom)
        return centers

    def _draw_text_center(
        self,
        text: str,
        center: Tuple[int, int],
        font: "pygame_types.font.Font",
        color: Tuple[int, int, int],
    ) -> None:
        surf = font.render(text, True, color)
        rect = surf.get_rect(center=center)
        self.screen.blit(surf, rect)

    def _pit_color(self, pit_idx: int, mouse_pos: Tuple[int, int]) -> Tuple[int, int, int]:
        if self.highlight_pit == pit_idx:
            return self.HIGHLIGHT
        if pit_idx not in self.game.legal_moves():
            return self.DISABLED
        if not self.players[self.game.state.player].is_human or self.animating_move:
            return self.DISABLED
        x, y = self.pit_centers[pit_idx]
        if (mouse_pos[0] - x) ** 2 + (mouse_pos[1] - y) ** 2 <= self.pit_radius ** 2:
            return self.PIT_HOVER
        return self.PIT

    def _store_color(self, pit_idx: int) -> Tuple[int, int, int]:
        if self.highlight_pit == pit_idx:
            return self.HIGHLIGHT
        return self.PIT

    def _animation_delay_ms(self) -> float:
        speed_factor = 1.0 - self.animation_speed_value
        return self.min_animation_delay_ms + speed_factor * (
            self.max_animation_delay_ms - self.min_animation_delay_ms
        )

    def _slider_knob_center(self) -> Tuple[int, int]:
        knob_x = self.slider_rect.left + round(self.animation_speed_value * self.slider_rect.width)
        return knob_x, self.slider_rect.centery

    def _update_slider_from_x(self, x_pos: int) -> None:
        relative_x = x_pos - self.slider_rect.left
        clamped = max(0, min(self.slider_rect.width, relative_x))
        self.animation_speed_value = clamped / self.slider_rect.width

    def _slider_hit_test(self, mouse_pos: Tuple[int, int]) -> bool:
        expanded_rect = self.slider_rect.inflate(0, 28)
        knob_x, knob_y = self._slider_knob_center()
        return expanded_rect.collidepoint(mouse_pos) or (
            (mouse_pos[0] - knob_x) ** 2 + (mouse_pos[1] - knob_y) ** 2 <= self.slider_knob_radius ** 2
        )

    def _start_move_animation(self, pit_index: int) -> bool:
        trace_steps = self.game.move_trace(self.game.state, pit_index)
        if not trace_steps:
            return False
        self.animating_move = True
        self.animation_steps = trace_steps
        self.animation_step_index = 0
        self.animation_elapsed_ms = 0.0
        self.pending_move = pit_index
        self.pending_player = self.game.state.player
        self.display_pits = trace_steps[0].pits
        self.highlight_pit = trace_steps[0].highlight_pit
        return True

    def _clear_animation_state(self) -> None:
        self.animating_move = False
        self.animation_steps = []
        self.animation_step_index = 0
        self.animation_elapsed_ms = 0.0
        self.pending_move = None
        self.pending_player = None
        self.display_pits = self.game.state.pits
        self.highlight_pit = None

    def _finish_move_animation(self) -> None:
        if self.pending_move is not None:
            self.game.apply_move(self.pending_move)
        self._clear_animation_state()

    def _advance_animation(self, delta_ms: float) -> None:
        if not self.animating_move:
            self.display_pits = self.game.state.pits
            self.highlight_pit = None
            return

        self.animation_elapsed_ms += delta_ms
        step_delay_ms = self._animation_delay_ms()
        while self.animation_elapsed_ms >= step_delay_ms and self.animating_move:
            self.animation_elapsed_ms -= step_delay_ms
            self.animation_step_index += 1
            if self.animation_step_index >= len(self.animation_steps):
                self._finish_move_animation()
                return
            step = self.animation_steps[self.animation_step_index]
            self.display_pits = step.pits
            self.highlight_pit = step.highlight_pit

    def _apply_agent_turn_if_needed(self) -> None:
        if self.game.game_over or self.animating_move:
            return
        current_player = self.game.state.player
        controller = self.players[current_player]
        if controller.is_human:
            return
        legal_moves = self.game.legal_moves()
        if not legal_moves:
            return
        chosen_move = controller.choose_move(self.game.state, self.game)
        self._start_move_animation(chosen_move)

    def _draw_slider(self) -> None:
        label = self.small_font.render("Animation speed", True, self.TEXT)
        self.screen.blit(label, (470, 492))

        pygame.draw.rect(self.screen, self.SLIDER_TRACK, self.slider_rect, border_radius=999)
        knob_x, knob_y = self._slider_knob_center()
        fill_rect = pygame.Rect(
            self.slider_rect.left,
            self.slider_rect.top,
            max(0, knob_x - self.slider_rect.left),
            self.slider_rect.height,
        )
        pygame.draw.rect(self.screen, self.SLIDER_FILL, fill_rect, border_radius=999)
        pygame.draw.circle(self.screen, self.SLIDER_KNOB, (knob_x, knob_y), self.slider_knob_radius)

        slower = self.small_font.render("Slower", True, self.TEXT)
        faster = self.small_font.render("Faster", True, self.TEXT)
        self.screen.blit(slower, (self.slider_rect.left - 64, 524))
        self.screen.blit(faster, (self.slider_rect.right + 12, 524))

    def _draw_board(self) -> None:
        state = self.game.state
        pits = self.display_pits if self.animating_move else state.pits
        self.screen.fill(self.BG)
        pygame.draw.rect(self.screen, self.BOARD, pygame.Rect(20, 60, 940, 400), border_radius=28)

        # Stores
        pygame.draw.rect(self.screen, self._store_color(13), self.store_rects[13], border_radius=40)
        pygame.draw.rect(self.screen, self._store_color(6), self.store_rects[6], border_radius=40)

        self._draw_text_center(str(pits[13]), self.store_rects[13].center, self.font, self.TEXT)
        self._draw_text_center(str(pits[6]), self.store_rects[6].center, self.font, self.TEXT)

        mouse_pos = pygame.mouse.get_pos()
        for i, (x, y) in self.pit_centers.items():
            color = self._pit_color(i, mouse_pos)
            pygame.draw.circle(self.screen, color, (x, y), self.pit_radius)
            self._draw_text_center(str(pits[i]), (x, y), self.font, self.TEXT)

        if self.game.game_over:
            if self.game.winner is None:
                status = "Game Over: Tie"
            else:
                status = f"Game Over: Player {self.game.winner + 1} wins"
        elif self.animating_move and self.pending_player is not None:
            status = f"Player {self.pending_player + 1} sowing"
        else:
            controller_label = self.players[state.player].name
            status = f"Player {state.player + 1} turn ({controller_label})"

        self.screen.blit(self.small_font.render(status, True, self.TEXT), (26, 20))
        self.screen.blit(
            self.small_font.render(f"States stored: {len(self.game.state_history)}", True, self.TEXT),
            (26, 510),
        )
        self.screen.blit(self.small_font.render(f"Opponent: {self.players[1].name}", True, self.TEXT), (390, 20))
        self.screen.blit(self.small_font.render("R = Reset", True, self.TEXT), (850, 20))
        self._draw_slider()

    def _pit_clicked(self, mouse_pos: Tuple[int, int]) -> Optional[int]:
        for pit_idx, (x, y) in self.pit_centers.items():
            if (mouse_pos[0] - x) ** 2 + (mouse_pos[1] - y) ** 2 <= self.pit_radius ** 2:
                return pit_idx
        return None

    def run(self) -> None:
        running = True
        while running:
            delta_ms = self.clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    self.game.reset()
                    self.slider_dragging = False
                    self._clear_animation_state()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if self._slider_hit_test(event.pos):
                        self.slider_dragging = True
                        self._update_slider_from_x(event.pos[0])
                        continue
                    if self.animating_move or not self.players[self.game.state.player].is_human:
                        continue
                    pit = self._pit_clicked(event.pos)
                    if pit is not None:
                        self._start_move_animation(pit)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self.slider_dragging = False
                elif event.type == pygame.MOUSEMOTION and self.slider_dragging:
                    self._update_slider_from_x(event.pos[0])

            self._advance_animation(delta_ms)
            self._apply_agent_turn_if_needed()
            self._draw_board()
            pygame.display.flip()

        pygame.quit()


def main() -> None:
    rules = GameRules()
    game = MancalaGame(rules)
    ui = MancalaUI(game)
    ui.run()


if __name__ == "__main__":
    main()
