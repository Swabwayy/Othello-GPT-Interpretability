import os
import sys
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

from othello_utils import OthelloBoardState

print("==================================================")
print("       OTHELLO BOARD SIMULATOR DIAGNOSTIC         ")
print("==================================================")

board = OthelloBoardState()

# ---------------------------------------------------------
# 1. Inspect Available Attributes and Methods
# ---------------------------------------------------------
print("\n[1] Object Attributes & State Representation:")
public_attrs = [attr for attr in dir(board) if not attr.startswith("__")]
print(f"Available attributes/methods: {public_attrs}")

print(f"Initial board matrix shape: {board.state.shape}")
print(f"Initial unique board values: {np.unique(board.state)}")

# Inspect initial center pieces (Row 3 & 4, Col 3 & 4 in 0-indexed coords)
center_slice = board.state[3:5, 3:5]
print("Initial 4 center squares (rows 3-4, cols 3-4):")
print(center_slice)

# ---------------------------------------------------------
# 2. Check Turn Handshake Convention (next_hand_color)
# ---------------------------------------------------------
print("\n[2] Player Turn and Move Handshake:")
has_next_hand = hasattr(board, "next_hand_color")
print(f"Has 'next_hand_color' attribute: {has_next_hand}")

if has_next_hand:
    initial_player = board.next_hand_color
    print(f"Initial next_hand_color (before Move 0): {initial_player}")
else:
    initial_player = None

valid_moves_start = board.get_valid_moves()
print(f"Initial legal moves count: {len(valid_moves_start)}")
print(f"Legal moves list: {valid_moves_start}")

# Play Move 0 (Black's opening move)
chosen_move = valid_moves_start[0]
r, c = chosen_move // 8, chosen_move % 8
print(f"\nExecuting Move 0: move index {chosen_move} (Row {r}, Col {c})...")

board.update([chosen_move])

if has_next_hand:
    player_after_move_0 = board.next_hand_color
    print(f"next_hand_color immediately AFTER update([move]): {player_after_move_0}")
    if player_after_move_0 == initial_player:
        print("-> ALERT: next_hand_color did NOT toggle. It represents the player who JUST moved.")
    else:
        print("-> CONFIRMED: next_hand_color toggled. It represents the player who is ABOUT to move.")

played_square_value = board.state[r, c]
print(f"Value written to square ({r}, {c}) on Move 0: {played_square_value}")

# ---------------------------------------------------------
# 3. Flips and Non-Monotonicity Check
# ---------------------------------------------------------
print("\n[3] Disc Flip Verification:")
# Play Move 1 (White's response)
valid_moves_1 = board.get_valid_moves()
chosen_move_1 = valid_moves_1[0]
r1, c1 = chosen_move_1 // 8, chosen_move_1 % 8
print(f"Executing Move 1: move index {chosen_move_1} (Row {r1}, Col {c1})...")

board_state_before_flip = board.state.copy()
board.update([chosen_move_1])

flipped_mask = (board_state_before_flip != 0) & (board.state != 0) & (board_state_before_flip != board.state)
flipped_coords = np.argwhere(flipped_mask)
print(f"Number of discs flipped during Move 1: {len(flipped_coords)}")
for coord in flipped_coords:
    fr, fc = coord
    print(f"  Square ({fr}, {fc}) flipped: {board_state_before_flip[fr, fc]} -> {board.state[fr, fc]}")

# ---------------------------------------------------------
# 4. Pass and Game Termination Behavior
# ---------------------------------------------------------
print("\n[4] Pass & Termination Mechanics:")
# Fast-forward a short random game until no moves remain
test_game = OthelloBoardState()
move_count = 0
terminated_reason = "Max moves reached"

while move_count < 60:
    vm = test_game.get_valid_moves()
    if not vm:
        terminated_reason = f"No valid moves returned at move {move_count}"
        break
    test_game.update([vm[0]])
    move_count += 1

print(f"Game simulation stopped at move {move_count}. Reason: {terminated_reason}")
if move_count < 60:
    print(f"Checking if player toggle allows opponent to move...")
    if hasattr(test_game, "next_hand_color"):
        curr = test_game.next_hand_color
        test_game.next_hand_color = -curr
        opponent_vm = test_game.get_valid_moves()
        print(f"Opponent legal moves after manual pass: {len(opponent_vm)} ({opponent_vm})")
        test_game.next_hand_color = curr

print("\n==================================================")
print("               DIAGNOSTIC COMPLETE                ")
print("==================================================")