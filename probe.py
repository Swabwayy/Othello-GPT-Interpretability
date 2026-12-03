"""Dual-parity linear probes for an Othello-GPT square (Empty / Mine / Theirs).

Keeps two distinct probes per layer: one for even token positions and one
for odd token positions. Positions are indexed from zero.

A label is relative to the ACTUAL next mover, including forced passes.
The engine resolves passes implicitly (without inserting a pass token).

Dependencies: torch, numpy, transformer_lens, scikit-learn, datasets
(othello_utils.py / othello_engine_utils.py are downloaded if absent).
"""

import csv
import os
import random
import sys
import urllib.request

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from transformer_lens import HookedTransformer

# =====================================================================
# Configuration
# =====================================================================
SEED = 42
TOTAL_GAMES = 1000
GAME_LENGTH = 59              # Within Othello-GPT's 59-token context
BATCH_SIZE = 64
EVAL_POSITIONS = range(5, 51) # Inclusive token indices 5..50
TARGET_ROW, TARGET_COL = 2, 1 # Chess-style B3 = column B, row 3 (zero-based [2,1])
PROBE_C = 10.0
PROBE_MAX_ITER = 2000
TEST_FRACTION = 0.20

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# =====================================================================
# Reproducibility and model
# =====================================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print('1. Loading Othello-GPT...')
model = HookedTransformer.from_pretrained('othello-gpt')
model.eval()
device = next(model.parameters()).device
if GAME_LENGTH > model.cfg.n_ctx:
    raise ValueError(
        f'GAME_LENGTH={GAME_LENGTH} exceeds model context {model.cfg.n_ctx}'
    )
print(f'   device={device}; n_layers={model.cfg.n_layers}; n_ctx={model.cfg.n_ctx}')

print('2. Preparing simulator...')
base_url = 'https://raw.githubusercontent.com/adamkarvonen/chess_llm_interpretability/master/'
for filename in ['othello_utils.py', 'othello_engine_utils.py']:
    file_path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.isfile(file_path):
        print(f'   Downloading {filename}...')
        urllib.request.urlretrieve(base_url + filename, file_path)

from othello_utils import OthelloBoardState

# The engine's stoi mapping defines token IDs 1..60 for playable squares.
# Token 0 is reserved; this experiment does not insert explicit pass tokens.
UNPLAYABLE = {27, 28, 35, 36}

def engine_to_model_token(move):
    if move in UNPLAYABLE or not 0 <= move < 64:
        raise ValueError(f'Invalid playable square: {move}')
    if move < 27:
        return move + 1
    if move < 35:
        return move - 1
    return move - 3

assert sorted(engine_to_model_token(m) for m in range(64) if m not in UNPLAYABLE) == list(range(1, 61))


def next_mover_color(board):
    """Actual next mover's color (+1 Black / -1 White), or None if terminal.

    `next_hand_color` is only the nominal next color. `get_valid_moves()`
    returns the OTHER player's moves when that nominal color must pass.
    `tentative_move` returns 1 (nominal player) or 2 (forced pass).
    Neither method mutates the board.
    """
    valid = board.get_valid_moves()
    if not valid:
        return None
    status = board.tentative_move(valid[0])
    if status == 1:
        return int(board.next_hand_color)
    if status == 2:
        return -int(board.next_hand_color)
    raise RuntimeError(f'Inconsistent simulator state: tentative_move={status}')


def relative_square_label(board):
    """0 = empty, 1 = Mine, 2 = Theirs, -1 = terminal/undefined."""
    square = int(board.state[TARGET_ROW, TARGET_COL])
    player = next_mover_color(board)
    if player is None:
        return -1  # 'Mine' is undefined after game termination.
    if square == 0:
        return 0
    return 1 if square == player else 2


# =====================================================================
# Generate dataset; accept 59-move prefixes exactly as in original code
# =====================================================================
print(f'3. Generating {TOTAL_GAMES} games with {GAME_LENGTH} placements...')
games = []
labels = []
passes_by_game = []
attempts = 0

while len(games) < TOTAL_GAMES:
    attempts += 1
    board = OthelloBoardState()
    game_moves, game_labels = [], []
    n_passes = 0

    for step in range(GAME_LENGTH):
        valid_moves = board.get_valid_moves()
        if not valid_moves:
            break  # Game over; try a new game if it had fewer than 59 moves.
        move = random.choice(valid_moves)
        # The simulator may be about to implicitly pass the nominal next player.
        if board.tentative_move(move) == 2:
            n_passes += 1

        board.update([move])
        game_moves.append(engine_to_model_token(move))
        game_labels.append(relative_square_label(board))

    if len(game_moves) != GAME_LENGTH:
        continue

    games.append(game_moves)
    labels.append(game_labels)
    passes_by_game.append(n_passes)
    if len(games) % 250 == 0:
        print(f'   Accepted {len(games)}/{TOTAL_GAMES} games...')

Y = np.asarray(labels, dtype=np.int8)
assert Y.shape == (TOTAL_GAMES, GAME_LENGTH)
assert np.all(Y[:, list(EVAL_POSITIONS)] >= 0), 'Unexpected terminal position in evaluation band'
print(f'   Accepted {TOTAL_GAMES} of {attempts} attempts')
print(f'   Implicit pass events in accepted prefixes: {sum(passes_by_game)}')

# Split by complete games, not individual move positions.
train_games, test_games = train_test_split(
    np.arange(TOTAL_GAMES), test_size=TEST_FRACTION, random_state=SEED
)
print(f'   Train games={len(train_games)}, test games={len(test_games)}')

# =====================================================================
# Cache residual activations from every layer, only for the time band used
# =====================================================================
print('4. Extracting residual-stream activations in mini-batches...')
positions = np.asarray(list(EVAL_POSITIONS), dtype=np.int64)
num_positions = len(positions)
position_to_col = {int(t): i for i, t in enumerate(positions)}
games_tensor = torch.tensor(games, dtype=torch.long)
num_layers = model.cfg.n_layers
layer_acts_batches = {layer: [] for layer in range(num_layers)}
hook_names = [f'blocks.{layer}.hook_resid_post' for layer in range(num_layers)]

with torch.inference_mode():
    for start in range(0, TOTAL_GAMES, BATCH_SIZE):
        batch = games_tensor[start:start+BATCH_SIZE].to(device)
        _, cache = model.run_with_cache(
            batch, names_filter=lambda name: name in hook_names
        )
        for layer in range(num_layers):
            # Cache only middle-band activations, reducing RAM vs 59 positions.
            layer_acts_batches[layer].append(
                cache[f'blocks.{layer}.hook_resid_post'][:, positions, :]
                .detach().cpu().numpy().copy()
            )
        del cache
        print(f'   Forward passes: {min(start+BATCH_SIZE,TOTAL_GAMES)}/{TOTAL_GAMES}', end='\r')
print()

layer_activations = {
    layer: np.concatenate(layer_acts_batches[layer], axis=0)
    for layer in range(num_layers)
}
del layer_acts_batches
assert all(x.shape[:2] == (TOTAL_GAMES, num_positions) for x in layer_activations.values())

# =====================================================================
# Parity coordinate sets and class distributions
# =====================================================================
print('5. Preparing even/odd datasets...')


def make_coords(game_ids, parity):
    """Return (game indices, positions in cached activation arrays)."""
    indexed_times = np.asarray(
        [position_to_col[int(t)] for t in positions if t % 2 == parity],
        dtype=np.int64
    )
    # This excludes terminal labels, although none are expected at t=5..50.
    game_indices = np.repeat(np.asarray(game_ids, dtype=np.int64), len(indexed_times))
    time_indices = np.tile(indexed_times, len(game_ids))
    good = Y[game_indices, positions[time_indices]] >= 0
    return game_indices[good], time_indices[good]

train_coords = {p: make_coords(train_games, p) for p in (0, 1)}
test_coords = {p: make_coords(test_games, p) for p in (0, 1)}


def labels_at(coords):
    g_idx, t_col = coords
    return Y[g_idx, positions[t_col]]


def class_distribution(y):
    counts = np.bincount(y, minlength=3)
    return counts, counts / counts.sum()

for parity, name in ((0, 'Even'), (1, 'Odd')):
    y_tr = labels_at(train_coords[parity])
    y_te = labels_at(test_coords[parity])
    counts, props = class_distribution(y_te)
    if set(np.unique(y_tr)) != {0, 1, 2}:
        raise ValueError(f'Training parity {parity} lacks one or more classes: {np.unique(y_tr)}')
    print(
        f'   {name}: train n={len(y_tr):,}, test n={len(y_te):,} | '
        f'test Empty/Mine/Theirs = {props[0]:.1%}/{props[1]:.1%}/{props[2]:.1%}'
    )

all_y_test = np.concatenate([labels_at(test_coords[p]) for p in (0, 1)])
counts, props = class_distribution(all_y_test)
print(f'   Combined class proportions: {props[0]:.1%} Empty, {props[1]:.1%} Mine, {props[2]:.1%} Theirs')

# =====================================================================
# Two separately trained probes (one even, one odd), at every layer
# =====================================================================
print('6. Training separate even- and odd-position probes...')
print(
    f"{'Layer':>5}  {'Train acc':>10}  {'Test acc':>9}  {'Balanced':>9}  "
    f"{'Occupied acc':>12}  {'Baseline':>9}  {'Even test':>9}  {'Odd test':>9}"
)
print('-' * 93)

results = []
matrices = {}
for layer in range(num_layers):
    acts = layer_activations[layer]
    train_preds, test_preds = {}, {}
    test_acc_by_parity = {}

    for parity in (0, 1):
        tr_coords, te_coords = train_coords[parity], test_coords[parity]
        X_train = acts[tr_coords]
        X_test = acts[te_coords]
        y_train = labels_at(tr_coords)
        y_test = labels_at(te_coords)

        probe = LogisticRegression(
            C=PROBE_C, max_iter=PROBE_MAX_ITER, solver='lbfgs'
        )
        probe.fit(X_train, y_train)
        train_preds[parity] = probe.predict(X_train)
        test_preds[parity] = probe.predict(X_test)
        test_acc_by_parity[parity] = accuracy_score(y_test, test_preds[parity])

    y_train_all = np.concatenate([labels_at(train_coords[p]) for p in (0, 1)])
    pred_train_all = np.concatenate([train_preds[p] for p in (0, 1)])
    y_test_all = np.concatenate([labels_at(test_coords[p]) for p in (0, 1)])
    pred_test_all = np.concatenate([test_preds[p] for p in (0, 1)])

    occupied_mask = y_test_all != 0
    row = {
        'layer': layer,
        'train_accuracy': accuracy_score(y_train_all, pred_train_all),
        'test_accuracy': accuracy_score(y_test_all, pred_test_all),
        'balanced_accuracy': balanced_accuracy_score(y_test_all, pred_test_all),
        # Accuracy of the original THREE-class prediction, restricted to occupied states.
        'occupied_accuracy': accuracy_score(y_test_all[occupied_mask], pred_test_all[occupied_mask]),
        # Two parity-specific majority labels chosen from TRAINING data only.
        'majority_baseline': sum(
            np.count_nonzero(
                labels_at(test_coords[p]) == np.bincount(
                    labels_at(train_coords[p]), minlength=3
                ).argmax()
            )
            for p in (0, 1)
        ) / len(y_test_all),
        'even_test_accuracy': test_acc_by_parity[0],
        'odd_test_accuracy': test_acc_by_parity[1],
        'test_n': len(y_test_all),
    }
    results.append(row)
    matrices[layer] = confusion_matrix(y_test_all, pred_test_all, labels=[0, 1, 2])
    print(
        f"{layer:>5}  {100*row['train_accuracy']:>9.2f}%  {100*row['test_accuracy']:>8.2f}%  "
        f"{100*row['balanced_accuracy']:>8.2f}%  {100*row['occupied_accuracy']:>11.2f}%  "
        f"{100*row['majority_baseline']:>8.2f}%  {100*row['even_test_accuracy']:>8.2f}%  "
        f"{100*row['odd_test_accuracy']:>8.2f}%"
    )

output_path = os.path.join(SCRIPT_DIR, 'dual_parity_probe_results.csv')
with open(output_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

# Useful diagnostic only; selecting the best layer on the test set is exploratory.
best_row = max(results, key=lambda row: row['test_accuracy'])
best_layer = best_row['layer']
print(f'\nBest test accuracy (descriptive only): Layer {best_layer}')
print('Combined test confusion matrix (rows=true, cols=predicted; order Empty/Mine/Theirs):')
print(matrices[best_layer])
print(f'\nSaved metrics: {output_path}')
print('NOTE: "occupied accuracy" means 3-class accuracy on states known to be occupied,')
print('      not the accuracy of a separately trained binary color probe.')
print('NOTE: Parity is MOVE-INDEX parity, not guaranteed player color after passes.')
