import os
import sys
import urllib.request
import torch
import numpy as np
import random
from transformer_lens import HookedTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

# =============================================================
# 1. Load Pretrained Othello-GPT
# =============================================================
print("1. Loading Othello-GPT model...")
model = HookedTransformer.from_pretrained("othello-gpt")

# =============================================================
# 2. Simulator Dependencies
# =============================================================
print("\n2. Ensuring Board Simulator Dependencies...")
base_url = "https://raw.githubusercontent.com/adamkarvonen/chess_llm_interpretability/master/"
for filename in ["othello_utils.py", "othello_engine_utils.py"]:
    file_path = os.path.join(script_dir, filename)
    if not os.path.exists(file_path):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(base_url + filename, file_path)

from othello_utils import OthelloBoardState

# =============================================================
# 3. Generate 1,000 Games & Track Non-Monotonic Square B3
# =============================================================
TOTAL_GAMES = 1000
print(f"\n3. Generating {TOTAL_GAMES} Synthetic Games and Tracking Square B3...")

games_batch_list = []
Y_labels_list = []

def engine_to_model_token(move):
    if move < 27:
        return move
    elif 28 < move < 35:
        return move - 2
    elif move > 36:
        return move - 4
    else:
        raise ValueError(f"Move {move} is an unplayable center square!")

while len(games_batch_list) < TOTAL_GAMES:
    board = OthelloBoardState()
    game_moves = []
    y_game = []
    
    for step in range(59):
        valid_moves = board.get_valid_moves()
        if not valid_moves:
            break 
            
        move = random.choice(valid_moves)
        board.update([move])
        
        model_token = engine_to_model_token(move)
        game_moves.append(model_token)
        
        # B3 corresponds to Row 2, Column 1
        square_val = board.state[2, 1]
        
        # next_hand_color represents the player about to make the next move
        current_player = getattr(board, "next_hand_color", None)
        if current_player is None:
            current_player = -1 if (step % 2 == 0) else 1
            
        if square_val == 0:
            y_game.append(-1)  # Empty square (ignored during disc ownership probing)
        elif square_val == current_player:
            y_game.append(1)   # Mine (owned by player about to move)
        else:
            y_game.append(0)   # Theirs (owned by opponent)
            
    if len(game_moves) == 59:
        games_batch_list.append(game_moves)
        Y_labels_list.append(y_game)
        
    if len(games_batch_list) % 250 == 0 and len(game_moves) == 59 and len(games_batch_list) > 0:
        print(f"   -> Generated {len(games_batch_list)} / {TOTAL_GAMES} games...")

games_batch = torch.tensor(games_batch_list)
Y_labels = np.array(Y_labels_list)  # Shape: (1000, 59)

# =============================================================
# 4. Forward Passes in Mini-Batches (Residual Stream Caching)
# =============================================================
print("\n4. Running forward passes in mini-batches (memory-safe)...")
BATCH_SIZE = 100
target_hooks = [f"blocks.{l}.hook_resid_post" for l in range(model.cfg.n_layers)]
layer_activations = {l: [] for l in range(model.cfg.n_layers)}

with torch.no_grad():
    for start_idx in range(0, TOTAL_GAMES, BATCH_SIZE):
        batch = games_batch[start_idx : start_idx + BATCH_SIZE]
        _, cache = model.run_with_cache(
            batch, 
            names_filter=lambda name: name in target_hooks
        )
        for l in range(model.cfg.n_layers):
            layer_activations[l].append(cache[f"blocks.{l}.hook_resid_post"].cpu())
        del cache

for l in range(model.cfg.n_layers):
    layer_activations[l] = torch.cat(layer_activations[l], dim=0).numpy()

# =============================================================
# 5. Game-Level Split & Black-to-Play Middle-Band Isolation
# =============================================================
print("\n5. Splitting by Games & Filtering for Black-to-Play (Middle Band)...")

# Disjoint game partition prevents temporal data leakage
train_game_idxs, test_game_idxs = train_test_split(
    np.arange(TOTAL_GAMES), test_size=0.2, random_state=42
)

# Filtering criteria:
# - B3 is occupied: Y_labels[g, t] != -1
# - Middle band moves (5 to 50): removes opening bias and saturated endgame
# - Black to play next: t % 2 == 1 (after White moves, next_hand_color == 1)
train_coords = [
    (g, t) for g in train_game_idxs for t in range(5, 51)
    if Y_labels[g, t] != -1 and (t % 2 == 1)
]
test_coords = [
    (g, t) for g in test_game_idxs for t in range(5, 51)
    if Y_labels[g, t] != -1 and (t % 2 == 1)
]

Y_train = np.array([Y_labels[g, t] for g, t in train_coords])
Y_test = np.array([Y_labels[g, t] for g, t in test_coords])

mine_pct = np.mean(Y_test) * 100
baseline = max(mine_pct, 100 - mine_pct)

print(f"-> Train samples (Black-to-play, moves 5-50): {len(Y_train)} moves across 800 games")
print(f"-> Test samples  (Black-to-play, moves 5-50): {len(Y_test)} moves across 200 games")
print(f"-> Test Class Balance:        {mine_pct:.1f}% Mine | {100 - mine_pct:.1f}% Theirs")
print(f"-> Test Majority Baseline:    {baseline:.2f}%\n")

# =============================================================
# 6. Multi-Layer Linear Probe Sweep
# =============================================================
print("================================================================")
print(f"{'Layer':<8}{'Train Acc':<15}{'Test Acc (Leak-Free)':<25}{'Status'}")
print("================================================================")

for layer in range(model.cfg.n_layers):
    acts = layer_activations[layer]
    X_train = np.array([acts[g, t] for g, t in train_coords])
    X_test = np.array([acts[g, t] for g, t in test_coords])
    
    probe = LogisticRegression(max_iter=1000)
    probe.fit(X_train, Y_train)
    
    train_acc = probe.score(X_train, Y_train) * 100
    test_acc = probe.score(X_test, Y_test) * 100
    
    status = "Baseline-level"
    if test_acc > baseline + 5:
        status = "Signal Emerges"
    if test_acc >= 80:
        status = "Strong Representation"
    if test_acc >= 90:
        status = "Full Emergence"
        
    print(f"Layer {layer:<3}{train_acc:>6.2f}%{test_acc:>18.2f}%            {status}")

print("================================================================")