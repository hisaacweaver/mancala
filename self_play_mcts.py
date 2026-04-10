from __future__ import annotations

import argparse

from mancala import GameRules, MancalaGame
from mcts_agent import MCTSAgent


class SelfPlayGame(MancalaGame):
    def __init__(self, rules: GameRules, save_records: bool):
        super().__init__(rules)
        self.save_records = save_records

    def _save_game_record(self) -> None:
        if self.save_records:
            super()._save_game_record()


def play_game(iterations: int, rollout_depth: int, save_records: bool) -> tuple[int | None, tuple[int, int], int]:
    game = SelfPlayGame(GameRules(), save_records=save_records)
    agents = (
        MCTSAgent(iterations=iterations, rollout_depth_limit=rollout_depth, name="MCTS Agent P1"),
        MCTSAgent(iterations=iterations, rollout_depth_limit=rollout_depth, name="MCTS Agent P2"),
    )

    while not game.game_over:
        current_agent = agents[game.state.player]
        move = current_agent.choose_move(game.state, game)
        game.apply_move(move)

    return game.winner, (game.state.pits[6], game.state.pits[13]), len(game.state_history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run headless MCTS-vs-MCTS Mancala self-play.")
    parser.add_argument("--games", type=int, default=1, help="Number of games to run.")
    parser.add_argument("--iterations", type=int, default=3000, help="MCTS iterations per move.")
    parser.add_argument("--rollout-depth", type=int, default=18, help="Rollout depth limit.")
    parser.add_argument(
        "--save-records",
        action="store_true",
        help="Persist each finished self-play game to game_records/.",
    )
    args = parser.parse_args()

    player_1_wins = 0
    player_2_wins = 0
    ties = 0

    for game_number in range(1, args.games + 1):
        winner, scores, total_states = play_game(
            iterations=args.iterations,
            rollout_depth=args.rollout_depth,
            save_records=args.save_records,
        )
        if winner == 0:
            player_1_wins += 1
            result_label = "Player 1"
        elif winner == 1:
            player_2_wins += 1
            result_label = "Player 2"
        else:
            ties += 1
            result_label = "Tie"

        print(
            f"Game {game_number}: {result_label} | "
            f"score {scores[0]}-{scores[1]} | "
            f"states {total_states}"
        )

    print(
        f"Summary: P1 wins={player_1_wins}, "
        f"P2 wins={player_2_wins}, ties={ties}, total_games={args.games}"
    )


if __name__ == "__main__":
    main()
