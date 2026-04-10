from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mancala import GameRules, MancalaGame
from mcts_agent import MCTSAgent

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None


AgentFactory = Callable[[], object]


@dataclass(frozen=True)
class MCTSConfig:
    iterations: int
    rollout_depth: int

    @property
    def label(self) -> str:
        return f"iter={self.iterations},depth={self.rollout_depth}"


@dataclass
class GameOutcome:
    winner: int | None
    stores: tuple[int, int]
    total_states: int
    total_moves: int
    elapsed_seconds: float


@dataclass
class ExperimentRow:
    config_iterations: int
    config_rollout_depth: int
    reference_iterations: int
    reference_rollout_depth: int
    games: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    avg_score_margin: float
    avg_states: float
    avg_move_time_ms: float
    total_runtime_s: float


class BenchmarkGame(MancalaGame):
    def _save_game_record(self) -> None:
        return


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def play_game(agent_factories: tuple[AgentFactory, AgentFactory]) -> GameOutcome:
    game = BenchmarkGame(GameRules())
    agents = (agent_factories[0](), agent_factories[1]())
    move_count = 0
    t0 = time.perf_counter()

    while not game.game_over:
        current_agent = agents[game.state.player]
        move = current_agent.choose_move(game.state, game)
        game.apply_move(move)
        move_count += 1

    elapsed = time.perf_counter() - t0
    return GameOutcome(
        winner=game.winner,
        stores=(game.state.pits[6], game.state.pits[13]),
        total_states=len(game.state_history),
        total_moves=move_count,
        elapsed_seconds=elapsed,
    )


def build_mcts_factory(config: MCTSConfig) -> AgentFactory:
    return lambda config=config: MCTSAgent(
        iterations=config.iterations,
        rollout_depth_limit=config.rollout_depth,
        name=config.label,
    )


def evaluate_config_vs_reference(
    config: MCTSConfig,
    reference: MCTSConfig,
    games: int,
    seed: int,
    experiment_index: int,
    total_experiments: int,
) -> ExperimentRow:
    print(
        f"[{experiment_index}/{total_experiments}] "
        f"Evaluating {config.label} vs reference {reference.label} over {games} games..."
    )

    config_factory = build_mcts_factory(config)
    reference_factory = build_mcts_factory(reference)

    wins = 0
    losses = 0
    draws = 0
    score_margins: list[float] = []
    state_counts: list[int] = []
    move_times_ms: list[float] = []
    experiment_t0 = time.perf_counter()

    progress_step = max(1, games // 5)

    for game_index in range(games):
        random.seed(seed + game_index)
        config_as_player0 = (game_index % 2 == 0)
        if config_as_player0:
            factories = (config_factory, reference_factory)
            config_player = 0
        else:
            factories = (reference_factory, config_factory)
            config_player = 1

        outcome = play_game(factories)
        p0_store, p1_store = outcome.stores
        config_store = p0_store if config_player == 0 else p1_store
        reference_store = p1_store if config_player == 0 else p0_store

        score_margins.append(float(config_store - reference_store))
        state_counts.append(outcome.total_states)
        move_times_ms.append((outcome.elapsed_seconds / max(1, outcome.total_moves)) * 1000.0)

        if outcome.winner is None:
            draws += 1
        elif outcome.winner == config_player:
            wins += 1
        else:
            losses += 1

        if (game_index + 1) % progress_step == 0 or game_index + 1 == games:
            print(
                f"  completed {game_index + 1}/{games} games | "
                f"current score W-L-D = {wins}-{losses}-{draws}"
            )

    total_runtime_s = time.perf_counter() - experiment_t0
    row = ExperimentRow(
        config_iterations=config.iterations,
        config_rollout_depth=config.rollout_depth,
        reference_iterations=reference.iterations,
        reference_rollout_depth=reference.rollout_depth,
        games=games,
        wins=wins,
        losses=losses,
        draws=draws,
        win_rate=(wins + 0.5 * draws) / games,
        avg_score_margin=statistics.fmean(score_margins),
        avg_states=statistics.fmean(state_counts),
        avg_move_time_ms=statistics.fmean(move_times_ms),
        total_runtime_s=total_runtime_s,
    )
    print(
        f"  finished {config.label} | win_rate={row.win_rate:.3f} | "
        f"avg_margin={row.avg_score_margin:.2f} | avg_move_time_ms={row.avg_move_time_ms:.2f}"
    )
    return row


def write_csv(path: Path, rows: list[ExperimentRow]) -> None:
    fieldnames = [
        "config_iterations",
        "config_rollout_depth",
        "reference_iterations",
        "reference_rollout_depth",
        "games",
        "wins",
        "losses",
        "draws",
        "win_rate",
        "avg_score_margin",
        "avg_states",
        "avg_move_time_ms",
        "total_runtime_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def write_markdown_summary(path: Path, rows: list[ExperimentRow], reference: MCTSConfig) -> None:
    lines = [
        "# MCTS Configuration Results",
        "",
        "Generated by `result_generation.py`.",
        "",
        f"Reference config: `iter={reference.iterations}, depth={reference.rollout_depth}`",
        "",
        "| Iterations | Rollout Depth | Games | W | L | D | Win Rate | Avg Margin | Avg States | Avg Move Time (ms) | Runtime (s) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda item: (item.config_iterations, item.config_rollout_depth)):
        lines.append(
            f"| {row.config_iterations} | {row.config_rollout_depth} | {row.games} | "
            f"{row.wins} | {row.losses} | {row.draws} | {row.win_rate:.3f} | "
            f"{row.avg_score_margin:.2f} | {row.avg_states:.2f} | "
            f"{row.avg_move_time_ms:.2f} | {row.total_runtime_s:.2f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_metric_grid(
    rows: list[ExperimentRow],
    iterations: list[int],
    rollout_depths: list[int],
    metric_name: str,
) -> list[list[float]]:
    by_key = {
        (row.config_iterations, row.config_rollout_depth): getattr(row, metric_name)
        for row in rows
    }
    return [
        [by_key[(iteration, depth)] for depth in rollout_depths]
        for iteration in iterations
    ]


def save_heatmap(
    values: list[list[float]],
    x_labels: list[int],
    y_labels: list[int],
    title: str,
    colorbar_label: str,
    output_path: Path,
) -> None:
    if plt is None:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(values, aspect="auto", origin="lower")
    ax.set_title(title)
    ax.set_xlabel("Rollout depth")
    ax.set_ylabel("Iterations")
    ax.set_xticks(range(len(x_labels)), labels=[str(label) for label in x_labels])
    ax.set_yticks(range(len(y_labels)), labels=[str(label) for label in y_labels])

    for y_index, row in enumerate(values):
        for x_index, value in enumerate(row):
            ax.text(x_index, y_index, f"{value:.2f}", ha="center", va="center", color="white")

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_runtime_plot(rows: list[ExperimentRow], output_path: Path) -> None:
    if plt is None:
        return

    ordered = sorted(rows, key=lambda row: (row.config_iterations, row.config_rollout_depth))
    labels = [f"{row.config_iterations}/{row.config_rollout_depth}" for row in ordered]
    values = [row.avg_move_time_ms for row in ordered]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, values)
    ax.set_title("Average Move Time by MCTS Configuration")
    ax.set_xlabel("Iterations / Rollout Depth")
    ax.set_ylabel("Average move time (ms)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate tables and plots comparing MCTSAgent configurations."
    )
    parser.add_argument("--games", type=int, default=12, help="Games per configuration matchup.")
    parser.add_argument(
        "--iterations",
        type=parse_int_list,
        default=[100, 500, 1000, 2000],
        help="Comma-separated MCTS iteration counts to test.",
    )
    parser.add_argument(
        "--rollout-depths",
        type=parse_int_list,
        default=[10, 18, 30],
        help="Comma-separated rollout depths to test.",
    )
    parser.add_argument(
        "--reference-iterations",
        type=int,
        default=2000,
        help="Reference MCTS iterations used for comparisons.",
    )
    parser.add_argument(
        "--reference-rollout-depth",
        type=int,
        default=30,
        help="Reference rollout depth used for comparisons.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Base random seed.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for generated outputs.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference = MCTSConfig(
        iterations=args.reference_iterations,
        rollout_depth=args.reference_rollout_depth,
    )

    configs = [
        MCTSConfig(iterations=iteration, rollout_depth=depth)
        for iteration in args.iterations
        for depth in args.rollout_depths
    ]

    print(f"Writing outputs to {output_dir}")
    print(f"Reference configuration: {reference.label}")
    print(f"Total configuration matchups: {len(configs)}")

    rows: list[ExperimentRow] = []
    for experiment_index, config in enumerate(configs, start=1):
        row = evaluate_config_vs_reference(
            config=config,
            reference=reference,
            games=args.games,
            seed=args.seed + experiment_index * 1000,
            experiment_index=experiment_index,
            total_experiments=len(configs),
        )
        rows.append(row)

    write_csv(output_dir / "mcts_config_comparison.csv", rows)
    write_markdown_summary(output_dir / "summary.md", rows, reference)

    if plt is not None:
        sorted_iterations = sorted(args.iterations)
        sorted_depths = sorted(args.rollout_depths)
        win_rate_grid = build_metric_grid(rows, sorted_iterations, sorted_depths, "win_rate")
        margin_grid = build_metric_grid(rows, sorted_iterations, sorted_depths, "avg_score_margin")
        runtime_grid = build_metric_grid(rows, sorted_iterations, sorted_depths, "avg_move_time_ms")

        save_heatmap(
            win_rate_grid,
            sorted_depths,
            sorted_iterations,
            "Win Rate vs Reference MCTS",
            "Win rate",
            output_dir / "win_rate_heatmap.png",
        )
        save_heatmap(
            margin_grid,
            sorted_depths,
            sorted_iterations,
            "Average Score Margin vs Reference MCTS",
            "Average score margin",
            output_dir / "score_margin_heatmap.png",
        )
        save_heatmap(
            runtime_grid,
            sorted_depths,
            sorted_iterations,
            "Average Move Time by Configuration",
            "Average move time (ms)",
            output_dir / "move_time_heatmap.png",
        )
        save_runtime_plot(rows, output_dir / "move_time_bar_chart.png")
        print(f"Saved tables and plots to {output_dir}")
    else:
        print(f"Saved tables to {output_dir}")
        print("matplotlib is not installed, so plot generation was skipped.")


if __name__ == "__main__":
    main()
