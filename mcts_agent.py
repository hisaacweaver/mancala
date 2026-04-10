from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from mancala import MancalaGame, State


@dataclass
class MCTSNode:
    state: State
    root_player: int
    parent: Optional[MCTSNode] = None
    move: Optional[int] = None
    untried_moves: list[int] = field(default_factory=list)
    children: list[MCTSNode] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0

    def uct_score(self, exploration_constant: float, parent_is_root_player: bool) -> float:
        """
        FIX: The selection decision is made AT THE PARENT. So we maximize
        if the parent (not this child) is the root player's turn.
        The old code used self.state.player (child's turn), which was one
        ply off and caused wrong selection on extra-turn chains.
        """
        if self.visits == 0:
            return float("inf")
        assert self.parent is not None
        average_value = self.value / self.visits
        exploitation = average_value if parent_is_root_player else 1.0 - average_value
        exploration = exploration_constant * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
        return exploitation + exploration

    def best_child(self, exploration_constant: float) -> MCTSNode:
        # Correct: pass the PARENT's player perspective, not the child's
        parent_is_root_player = self.state.player == self.root_player
        return max(
            self.children,
            key=lambda child: child.uct_score(exploration_constant, parent_is_root_player),
        )


@dataclass
class MCTSAgent:
    iterations: int = 10000
    exploration_constant: float = 1.4
    rollout_depth_limit: int = 50
    is_human: bool = False
    name: str = "MCTS Agent"
    # FIX: Use a dict for O(1) state lookup instead of O(tree_size) walk
    _state_cache: dict = field(default_factory=dict, init=False, repr=False)
    cached_root: Optional[MCTSNode] = field(default=None, init=False, repr=False)

    def choose_move(self, state: State, game: MancalaGame) -> int:
        legal_moves = game.legal_moves(state)
        if not legal_moves:
            raise ValueError("Agent was asked to choose a move with no legal moves.")
        if len(legal_moves) == 1:
            return legal_moves[0]

        root = self._prepare_root(state, game)

        for _ in range(self.iterations):
            node = root

            # Selection
            while not node.untried_moves and node.children and not game.is_terminal(node.state):
                node = node.best_child(self.exploration_constant)

            # Expansion
            if node.untried_moves and not game.is_terminal(node.state):
                move = node.untried_moves.pop(0)
                result = game.next_state(node.state, move)
                if result is None:
                    continue
                next_state, _ = result
                child = MCTSNode(
                    state=next_state,
                    root_player=root.root_player,
                    parent=node,
                    move=move,
                    # FIX: Use lightweight ordering (no next_state calls per move)
                    untried_moves=self._ordered_moves_cheap(next_state, game, root.root_player),
                )
                node.children.append(child)
                # Register in cache for O(1) reuse lookup
                self._state_cache[self._state_key(next_state)] = child
                node = child

            # Simulation
            outcome = self._simulate(node.state, game, root.root_player)

            # Backpropagation
            while node is not None:
                node.visits += 1
                node.value += outcome
                node = node.parent

        if not root.children:
            return legal_moves[0]

        best_child = max(
            root.children,
            key=lambda child: (child.visits, child.value / child.visits if child.visits else 0.0),
        )
        self.cached_root = best_child
        self.cached_root.parent = None
        # Reset cache to only nodes reachable from the new root
        self._state_cache = {}
        self._register_subtree(best_child)
        return best_child.move if best_child.move is not None else legal_moves[0]

    def _state_key(self, state: State) -> tuple:
        """Hashable key for a state. Adjust fields to match your State dataclass."""
        return (tuple(state.pits), state.player)

    def _register_subtree(self, node: MCTSNode) -> None:
        """Populate the cache with all nodes in the kept subtree."""
        self._state_cache[self._state_key(node.state)] = node
        for child in node.children:
            self._register_subtree(child)

    def _prepare_root(self, state: State, game: MancalaGame) -> MCTSNode:
        # FIX: O(1) lookup via cache instead of recursive tree walk
        key = self._state_key(state)
        if key in self._state_cache:
            reused = self._state_cache[key]
            reused.parent = None
            self.cached_root = reused
            return reused

        root = MCTSNode(
            state=state,
            root_player=state.player,
            untried_moves=self._ordered_moves_cheap(state, game, state.player),
        )
        self._state_cache = {key: root}
        self.cached_root = root
        return root

    def _simulate(self, state: State, game: MancalaGame, root_player: int) -> float:
        rollout_state = state
        depth = 0

        while not game.is_terminal(rollout_state) and depth < self.rollout_depth_limit:
            legal_moves = game.legal_moves(rollout_state)
            if not legal_moves:
                break
            # FIX: Use cheap rollout policy — no next_state fan-out per move
            rollout_move = self._rollout_move_cheap(rollout_state, game, root_player)
            result = game.next_state(rollout_state, rollout_move)
            if result is None:
                break
            rollout_state, _ = result
            depth += 1

        if game.is_terminal(rollout_state):
            return self._score_terminal_state(rollout_state, game, root_player)
        return self._evaluate_state(rollout_state, game, root_player)

    def _rollout_move_cheap(self, state: State, game: MancalaGame, root_player: int) -> int:
        """
        Fast rollout heuristic that avoids calling next_state for every move.
        Priority (in order, all O(1) to check):
          1. Any move that lands exactly in your store (guaranteed extra turn + point)
          2. Any move that captures (last stone lands in your empty pit opposite a full pit)
          3. Weighted random from remaining
        """
        legal_moves = game.legal_moves(state)
        player = state.player
        store_index = 6 if player == 0 else 13
        side = range(0, 6) if player == 0 else range(7, 13)
        pits = state.pits

        extra_turn_moves = []
        capture_moves = []
        other_moves = []

        for move in legal_moves:
            stones = pits[move]
            if stones == 0:
                other_moves.append(move)
                continue

            landing = (move + stones) % 14
            if landing == store_index:
                extra_turn_moves.append(move)
            elif self._is_capture(pits, landing, player):
                capture_moves.append(move)
            else:
                other_moves.append(move)

        # Pick best category available, with some randomness to avoid determinism
        if extra_turn_moves:
            return random.choice(extra_turn_moves)
        if capture_moves and random.random() < 0.8:
            return random.choice(capture_moves)
        if other_moves:
            return random.choice(other_moves)
        return random.choice(legal_moves)

    def _is_capture(self, pits: list[int], landing: int, player: int) -> bool:
        """Check if landing index is an empty pit on your own side opposite a non-empty pit."""
        own_side = range(0, 6) if player == 0 else range(7, 13)
        if landing not in own_side:
            return False
        if pits[landing] != 0:
            return False
        opposite = 12 - landing  # works for both sides: 0<->12, 1<->11, ..., 5<->7
        return pits[opposite] > 0

    def _ordered_moves_cheap(self, state: State, game: MancalaGame, root_player: int) -> list[int]:
        """
        Order moves without calling next_state N times.
        Uses the same O(1)-per-move heuristics as the rollout policy.
        """
        legal_moves = game.legal_moves(state)
        player = state.player
        store_index = 6 if player == 0 else 13
        pits = state.pits

        def priority(move: int) -> int:
            stones = pits[move]
            if stones == 0:
                return 0
            landing = (move + stones) % 14
            if landing == store_index:
                return 3  # Extra turn + store point — best
            if self._is_capture(pits, landing, player):
                return 2  # Capture
            # Prefer moves that leave fewer stones on opponent's side (rough heuristic)
            return 1

        return sorted(legal_moves, key=priority, reverse=True)

    def _evaluate_state(self, state: State, game: MancalaGame, root_player: int) -> float:
        if game.is_terminal(state):
            return self._score_terminal_state(state, game, root_player)

        opponent = 1 - root_player
        root_store = state.pits[6 if root_player == 0 else 13]
        opponent_store = state.pits[13 if root_player == 0 else 6]
        root_side = sum(state.pits[i] for i in self._side_range(root_player))
        opponent_side = sum(state.pits[i] for i in self._side_range(opponent))

        root_extra_turns = 0
        opponent_extra_turns = 0
        if state.player == root_player:
            root_extra_turns = sum(
                1 for move in game.legal_moves(state) if self._has_extra_turn(state, move, game)
            )
        elif state.player == opponent:
            opponent_extra_turns = sum(
                1 for move in game.legal_moves(state) if self._has_extra_turn(state, move, game)
            )

        raw_score = (
            3.5 * (root_store - opponent_store)
            + 1.0 * (root_side - opponent_side)
            + 2.0 * (root_extra_turns - opponent_extra_turns)
        )
        return 1.0 / (1.0 + math.exp(-raw_score / 8.0))

    def _has_extra_turn(self, state: State, move: int, game: MancalaGame) -> bool:
        result = game.next_state(state, move)
        if result is None:
            return False
        next_state, ended = result
        return not ended and next_state.player == state.player

    def _score_terminal_state(self, state: State, game: MancalaGame, root_player: int) -> float:
        winner = game.winner_for_state(state)
        if winner == -1:
            return 0.5
        if winner == root_player:
            return 1.0
        return 0.0

    def _side_range(self, player: int) -> range:
        return range(0, 6) if player == 0 else range(7, 13)