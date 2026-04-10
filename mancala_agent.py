from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from mancala import MancalaGame, State

class PlayerController(Protocol):
    is_human: bool
    name: str

    def choose_move(self, state: State, game: MancalaGame) -> int:
        ...


@dataclass(frozen=True)
class HumanPlayer:
    is_human: bool = True
    name: str = "Human"

    def choose_move(self, state: State, game: MancalaGame) -> int:
        raise RuntimeError("Human players do not choose moves automatically.")


@dataclass(frozen=True)
class MostBeadsAgent:
    is_human: bool = False
    name: str = "Most Beads Agent"

    def choose_move(self, state: State, game: MancalaGame) -> int:
        legal_moves = game.legal_moves(state)
        if not legal_moves:
            raise ValueError("Agent was asked to choose a move with no legal moves.")
        return max(legal_moves, key=lambda pit_index: (state.pits[pit_index], -pit_index))


@dataclass(frozen=True)
class LeastBeadsAgent:
    is_human: bool = False
    name: str = "Least Beads Agent"

    def choose_move(self, state: State, game: MancalaGame) -> int:
        legal_moves = game.legal_moves(state)
        if not legal_moves:
            raise ValueError("Agent was asked to choose a move with no legal moves.")
        return min(legal_moves, key=lambda pit_index: (state.pits[pit_index], pit_index))
