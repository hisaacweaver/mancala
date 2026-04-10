# Mancala With Monte Carlo Tree Search

This repository contains a self-contained implementation of two-player Mancala, including:

- A playable `pygame` UI for human-vs-agent games
- Simple heuristic baseline agents
- A Monte Carlo Tree Search agent
- A headless self-play runner for MCTS-vs-MCTS experiments
- Saved JSON game records for later analysis

## Repository Contents

- `mancala.py`: core game rules, state transitions, move tracing, `pygame` UI
- `mcts_agent.py`: MCTS implementation used for gameplay and experiments
- `mancala_agent.py`: simple baseline agents and player interface
- `self_play_mcts.py`: command-line MCTS self-play runner
- `game_records/`: saved game trajectories in JSON format
- `tests/test_mancala.py`: basic correctness and sanity tests

## Problem Formulation

The environment is standard Mancala with:

- 6 pits per side
- 4 stones per pit initially
- capture rule enabled
- extra-turn rule enabled
- game termination when either side is empty, with remaining stones collected into stores

The state is represented by:

- `pits`: a length-14 tuple
- `player`: the current player index, `0` or `1`

The main planning method is Monte Carlo Tree Search. The tree policy uses UCT, expansions reuse subtrees between moves, rollouts use a lightweight heuristic policy, and leaf states are evaluated with a heuristic value function when a rollout hits the depth limit.

## Dependencies

Python 3.11+ is recommended. Project dependencies are listed in `requirements.txt`.

## Installation

### Ubuntu and Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Project

### Play the game in the UI

```bash
python mancala.py
```

When the UI opens, choose your opponent from the menu. You play as the bottom side.

### Run headless MCTS self-play

```bash
python self_play_mcts.py --games 10 --iterations 3000 --rollout-depth 18
```

To save the resulting game histories:

```bash
python self_play_mcts.py --games 10 --iterations 3000 --rollout-depth 18 --save-records
```

Example output:

```text
Game 1: Player 1 | score 28-20 | states 35
Game 2: Player 2 | score 24-24 | states 33
Summary: P1 wins=5, P2 wins=4, ties=1, total_games=10
```

## Reproducing Key Results

For a reproducible submission with the current repository, the main results should be framed as:

1. Correct game-rule implementation
2. Legal and stable MCTS behavior
3. Headless self-play outcomes under fixed search parameters

Suggested reproduction workflow:

### 1. Play a game of mancala

```bash
python mancala.py
```

### 2. Run a small self-play experiment

```bash
python self_play_mcts.py --games 20 --iterations 2000 --rollout-depth 18
```

### 3. Run a larger self-play experiment

```bash
python self_play_mcts.py --games 100 --iterations 3000 --rollout-depth 18 --save-records
```

### 4. Archive the produced records

Saved JSON trajectories will be written under `game_records/`.

## Results

The repository includes `result_generation.py`, which compares multiple MCTS configurations against a fixed reference MCTS setting and writes outputs into `results/`.

Example command:

```bash
python result_generation.py
```

This generates:

- `results/mcts_config_comparison.csv`: raw experiment table
- `results/summary.md`: readable Markdown summary
- `results/win_rate_heatmap.png`: win rate of each tested configuration against the reference configuration
- `results/score_margin_heatmap.png`: average final score margin of each tested configuration against the reference configuration
- `results/move_time_heatmap.png`: average move time for each configuration
- `results/move_time_bar_chart.png`: move-time comparison across all tested configurations

By default, the tested configurations vary over:

- MCTS iterations
- rollout depth

and are compared against a fixed reference MCTS configuration.

### How to Read the Heatmaps

All heatmaps use the same configuration grid:

- x-axis: rollout depth
- y-axis: MCTS iterations
- each cell: one tested MCTS configuration

The comparison is always relative to the fixed reference MCTS configuration used in the experiment.

#### Win Rate Heatmap

`win_rate_heatmap.png` shows the tested configuration's win rate against the reference configuration.

- `1.00` means the tested configuration won every game
- `0.50` means the tested configuration was roughly even with the reference
- `0.00` means the tested configuration lost every game

This plot is useful for identifying which settings are stronger or weaker than the chosen reference.

#### Score Margin Heatmap

`score_margin_heatmap.png` shows:

- average tested score minus average reference score

Interpretation:

- positive value: the tested configuration tends to beat the reference by that many points
- negative value: the tested configuration tends to lose by that many points
- near zero: the two configurations are closely matched

This plot is useful because two configurations can have similar win rates but very different average margins.

#### Move Time Heatmap

`move_time_heatmap.png` shows the average move time in milliseconds for each tested configuration.

Interpretation:

- larger values mean that configuration is more computationally expensive
- increasing iterations usually increases runtime
- deeper rollouts may also increase runtime, though often less strongly than iteration count

This heatmap helps identify the tradeoff between playing strength and computation cost.

### General Interpretation of Results

The most useful way to interpret the results is to look at all metrics together:

- win rate measures relative playing strength
- average score margin shows how decisively a configuration wins or loses
- average move time measures computational cost

The best practical configuration is not always the one with the highest win rate. In many cases, a slightly weaker configuration may be preferable if it is much faster.

Typical patterns to expect:

- higher iteration counts generally improve strength but increase runtime
- deeper rollouts may help, but the benefit depends on the quality of the rollout policy
- if many nearby cells are close to `0.50` win rate and near zero score margin, those configurations are probably similar in strength
- if low-iteration or shallow-depth cells show low win rate and strongly negative score margin, those settings are clearly weaker than the reference

Because the heatmaps are relative to a reference MCTS configuration, they should be interpreted as comparative diagnostics rather than absolute measures of agent quality.

## Game Record Format

Saved records are JSON files with:

- timestamp
- winner
- game-over flag
- total number of stored states
- full state trajectory

Each state entry contains:

- `player`: 1-based player index for display
- `pits`: 14-element board vector

## Limitations

- There is currently no automated benchmarking script producing publication-ready figures
- There is no fixed random seed interface in the self-play script
- Dependencies are not pinned in a `requirements.txt`
- The current repository does not include learning-based agents or training code
