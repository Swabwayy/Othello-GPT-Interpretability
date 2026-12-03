"""Othello-GPT: B3 linear probes, layer-5 steering, and behavioral controls.

Requirements: torch, transformer_lens, numpy, scikit-learn; the engine utility
is downloaded from the adamkarvonen/chess_llm_interpretability repository if
it is not present beside this script.

What this measures:
  * 3-class (Empty/Black/White) B3 decodability on game-held-out data.
  * Layer-6 probe margin changes after intervening at layer 5.
  * The part of the layer-6 margin shift predicted by residual identity carry.
  * Full-vocabulary and legal-conditional KL, legal move probability mass,
    actual-next-token probability/rank, compared with orthogonal controls.

IMPORTANT: The supplied simulator implicitly handles forced passes by returning
opponent moves when the nominal side cannot move. Its game records are lists
of placements, without inserting an explicit pass token. A full game can have
60 placements, but the checkpoint accepts at most 59 input tokens; move 60
is valid as a prediction target, not as the 60th input position. Odd token positions
are retained by default to match the user's earlier probe experiments, but
odd position does not always mean Black-to-play after an implicit pass.

Interpretation caution: high probe accuracy or a probe class flip alone is not
proof that the model uses the probed feature to decide its next move.
"""

import csv
import os
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from transformer_lens import HookedTransformer

# -----------------------------------------------------------------------------
# Experiment settings. Increase N_EVAL_POSITIONS for the final experiment.
# -----------------------------------------------------------------------------
SEED = 42
TOTAL_GAMES = 1000
MIN_GAME_LENGTH = 30
TEST_FRACTION = 0.20
ODD_POSITIONS_ONLY = True   # Comparison with the original ~98% probe results
EDGE_EXCLUSION = 5         # Do not probe the first/last few moves

INTERVENTION_LAYER = 5
DOWNSTREAM_LAYER = 6
PROBE_LAYERS = (4, 5, 6)
FRACTIONS = (-0.20, -0.10, -0.05, 0.05, 0.10, 0.20)
N_EVAL_POSITIONS = 60       # Suggested final run: 100-200
N_RANDOM_CONTROLS = 30
CONTROL_BATCH_SIZE = 15     # Lower if you encounter GPU out-of-memory
PRINT_EXAMPLES = 5

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "othello_b3_results"
HOOK5 = f"blocks.{INTERVENTION_LAYER}.hook_resid_post"
HOOK6 = f"blocks.{DOWNSTREAM_LAYER}.hook_resid_post"
PROBE_HOOKS = {l: f"blocks.{l}.hook_resid_post" for l in PROBE_LAYERS}
TARGET_R, TARGET_C = 2, 1   # B3: 0-indexed row 2, column 1


def board_label(board_value):
    if board_value == 0:
        return 0  # Empty
    if board_value == 1:
        return 1  # Black
    if board_value == -1:
        return 2  # White
    raise ValueError(f"Unexpected board value: {board_value}")


def eligible_steps(game):
    """Steps with a next token to predict, away from either game boundary."""
    n = len(game["tokens"])
    # At t, logits predict token t+1. Allow no positions in the final EDGE_EXCLUSION.
    for t in range(EDGE_EXCLUSION, n - EDGE_EXCLUSION - 1):
        if ODD_POSITIONS_ONLY and t % 2 != 1:
            continue
        if game["legal_next"][t]:
            yield t


def get_bw_margin(probe, activations):
    """Return Black-vs-White score(s) for one or several residual vectors."""
    x = np.asarray(activations)
    if x.ndim == 1:
        x = x[None, :]
    scores = probe.decision_function(x)
    return scores[:, 1] - scores[:, 2]


def get_pred_class(probe, activations):
    x = np.asarray(activations)
    if x.ndim == 1:
        x = x[None, :]
    return probe.predict(x)


def mean_sd(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0


def experiment_metrics(logits, baseline_logp, legal_ids, next_id):
    """Return metrics for a batch of last-position logits against one baseline.

    Use float64 for stable divergences, and include *all 61* token IDs.
    Legal-conditional KL renormalizes both distributions over legal moves.
    """
    z = logits.detach().to(torch.float64)
    if z.ndim == 1:
        z = z[None, :]
    base_lp = baseline_logp.to(device=z.device, dtype=torch.float64)
    logp = torch.log_softmax(z, dim=-1)
    probs = logp.exp()
    base_p = base_lp.exp()

    kl_full = (base_p[None, :] * (base_lp[None, :] - logp)).sum(dim=-1)
    kl_full = kl_full.clamp_min(0.0)

    legal_index = torch.as_tensor(legal_ids, dtype=torch.long, device=z.device)
    base_legal_lp = torch.log_softmax(base_lp[legal_index], dim=-1)
    new_legal_lp = torch.log_softmax(logp[:, legal_index], dim=-1)
    legal_kl = (
        base_legal_lp.exp()[None, :] *
        (base_legal_lp[None, :] - new_legal_lp)
    ).sum(dim=-1).clamp_min(0.0)

    next_logits = z[:, next_id]
    next_rank = 1 + (z > next_logits[:, None]).sum(dim=-1)
    top_tokens = z.argmax(dim=-1)
    top1_is_legal = (top_tokens[:, None] == legal_index[None, :]).any(dim=-1)

    return {
        "kl_full": kl_full.cpu().numpy(),
        "kl_legal": legal_kl.cpu().numpy(),
        "legal_mass": probs[:, legal_index].sum(dim=-1).cpu().numpy(),
        "next_prob": probs[:, next_id].cpu().numpy(),
        "next_rank": next_rank.cpu().numpy(),
        "top1_is_legal": top1_is_legal.cpu().numpy(),
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("1. Loading model and simulator...")
    model = HookedTransformer.from_pretrained("othello-gpt")
    model.eval()  # Disable dropout for a well-defined intervention comparison.
    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    # Othello has up to 60 placed discs, but this checkpoint accepts only
    # 59 *input* positions.  The model predicts move 60 from input move 59.
    # Keep full games as ground truth; limit only tensors passed to the model.
    max_model_tokens = int(model.cfg.n_ctx)
    if hasattr(model, "pos_embed") and hasattr(model.pos_embed, "W_pos"):
        max_model_tokens = min(max_model_tokens, int(model.pos_embed.W_pos.shape[0]))
    if max_model_tokens < 2:
        raise RuntimeError(f"Unexpected model context length: {max_model_tokens}")
    print(f"   model input context limit: {max_model_tokens} tokens")

    engine_path = SCRIPT_DIR / "othello_engine_utils.py"
    if not engine_path.exists():
        base_url = "https://raw.githubusercontent.com/adamkarvonen/chess_llm_interpretability/master/"
        urllib.request.urlretrieve(base_url + "othello_engine_utils.py", engine_path)
    sys.path.insert(0, str(SCRIPT_DIR))
    from othello_engine_utils import OthelloBoardState, stoi

    # The reference `stoi` maps 0..63 engine squares to 1..60 model tokens;
    # there are no tokens for the four initially occupied center squares.
    PLAYABLE = tuple(i for i in range(64) if i not in (27, 28, 35, 36))
    assert len(PLAYABLE) == 60
    assert [stoi[m] for m in PLAYABLE] == list(range(1, 61))
    assert stoi[-100] == 0
    assert model.cfg.d_vocab == 61, f"Expected 61 input tokens, got {model.cfg.d_vocab}"
    print(f"   device={device}, model dtype={model_dtype}; token mapping validated")

    print(f"2. Generating {TOTAL_GAMES} random completed games...")
    games = []
    total_implicit_passes = 0
    attempts = 0
    while len(games) < TOTAL_GAMES:
        attempts += 1
        if attempts > 50 * TOTAL_GAMES:
            raise RuntimeError("Too many rejected games; inspect MIN_GAME_LENGTH/simulator.")
        board = OthelloBoardState()
        tokens, states, legal_next = [], [], []
        implicit_passes = 0
        while len(tokens) < 60:
            legal_moves = board.get_valid_moves()
            if not legal_moves:
                break  # In this engine, both players lack legal moves.
            move = random.choice(legal_moves)
            # 2 means the nominal player had to forfeit, so opponent moves.
            if board.tentative_move(move) == 2:
                implicit_passes += 1
            board.update([move])
            tokens.append(stoi[move])
            states.append(board.state.copy())
            legal_next.append([stoi[m] for m in board.get_valid_moves()])

        if len(tokens) >= MIN_GAME_LENGTH:
            # Every recorded following move should have been legal at time t.
            for t in range(len(tokens) - 1):
                if tokens[t + 1] not in legal_next[t]:
                    raise AssertionError(f"Illegal next move generated at step {t}.")
            games.append({
                "tokens": tokens, "states": states,
                "legal_next": legal_next, "implicit_passes": implicit_passes,
            })
            total_implicit_passes += implicit_passes
        if len(games) % 200 == 0 and len(games) > 0 and attempts % 200 == 0:
            print(f"   {len(games)}/{TOTAL_GAMES} games accepted")

    train_games, test_games = train_test_split(
        games, test_size=TEST_FRACTION, random_state=SEED
    )
    print(f"   train={len(train_games)} games, test={len(test_games)} games")
    print(f"   recorded implicit pass events: {total_implicit_passes}")
    print("   NOTE: The engine handles passes implicitly; no pass token is inserted.")
    print(f"   Full games can contain 60 placements; model inputs capped at {max_model_tokens}.")

    print("3. Extracting activations and fitting 3-class probes...")

    def model_eligible_steps(game):
        # An input step t must fit the checkpoint's learned position embeddings.
        # Its target move t+1 may be the 60th placement; that is fine because
        # the target is never *fed* into the model at position 59.
        return [t for t in eligible_steps(game) if t < max_model_tokens]

    def extract(games_subset):
        xs = {l: [] for l in PROBE_LAYERS}
        ys = []
        for game in games_subset:
            # IMPORTANT: an Othello game may have 60 placements, whereas this
            # model has only 59 positional embeddings. Do not feed move 60.
            input_tokens = game["tokens"][:max_model_tokens]
            tokens = torch.tensor([input_tokens], dtype=torch.long, device=device)
            assert tokens.shape[1] <= max_model_tokens
            with torch.no_grad():
                _, cache = model.run_with_cache(
                    tokens,
                    names_filter=lambda name: name in PROBE_HOOKS.values(),
                )
            steps = model_eligible_steps(game)
            labels = [board_label(game["states"][t][TARGET_R, TARGET_C]) for t in steps]
            ys.extend(labels)
            for l in PROBE_LAYERS:
                act = cache[PROBE_HOOKS[l]][0].detach().cpu().numpy()
                if steps:
                    xs[l].append(act[steps])
        return {
            l: np.concatenate(xs[l], axis=0) for l in PROBE_LAYERS
        }, np.asarray(ys, dtype=np.int64)

    X_train, Y_train = extract(train_games)
    X_test, Y_test = extract(test_games)
    print(f"   train samples={len(Y_train)}, test samples={len(Y_test)}")
    print(f"   test label counts (0=Empty, 1=Black, 2=White): {dict(Counter(Y_test))}")
    probes, directions = {}, {}
    for l in PROBE_LAYERS:
        probe = LogisticRegression(C=10.0, max_iter=1000)
        probe.fit(X_train[l], Y_train)
        np.testing.assert_array_equal(probe.classes_, np.array([0, 1, 2]))
        preds = probe.predict(X_test[l])
        acc = accuracy_score(Y_test, preds)
        balanced = balanced_accuracy_score(Y_test, preds)
        print(f"   Layer {l}: test acc={acc:.2%}, balanced acc={balanced:.2%}")
        print("   confusion matrix:\n", confusion_matrix(Y_test, preds, labels=[0, 1, 2]))
        bw = probe.coef_[1] - probe.coef_[2]
        directions[l] = torch.as_tensor(bw / np.linalg.norm(bw),
                                        device=device, dtype=model_dtype)
        probes[l] = probe

    w5 = directions[INTERVENTION_LAYER]
    w6_raw = probes[DOWNSTREAM_LAYER].coef_[1] - probes[DOWNSTREAM_LAYER].coef_[2]
    w6_unit = w6_raw / np.linalg.norm(w6_raw)
    w5_np = w5.detach().cpu().numpy().astype(np.float64)
    print(f"   cos(L5 probe direction, L6 probe direction)={np.dot(w5_np, w6_unit):+.4f}")

    print("4. Constructing orthogonal random controls and stratified positions...")
    d_model = model.cfg.d_model
    w5_normal = w5_np / np.linalg.norm(w5_np)
    rand_vectors = rng.standard_normal((N_RANDOM_CONTROLS, d_model))
    rand_vectors -= (rand_vectors @ w5_normal)[:, None] * w5_normal[None, :]
    rand_vectors /= np.linalg.norm(rand_vectors, axis=1, keepdims=True)
    # Orthogonality is approximate because the model typically uses float32.
    assert np.max(np.abs(rand_vectors @ w5_normal)) < 1e-10
    control_directions = torch.as_tensor(rand_vectors, device=device, dtype=model_dtype)

    # Choose at most one position per held-out game, approximately balanced
    # across Empty, Black and White target-square states.
    buckets = {0: [], 1: [], 2: []}
    for g_idx, game in enumerate(test_games):
        per_class = {0: [], 1: [], 2: []}
        for t in model_eligible_steps(game):
            label = board_label(game["states"][t][TARGET_R, TARGET_C])
            per_class[label].append(t)
        for label in buckets:
            if per_class[label]:
                buckets[label].append((g_idx, int(rng.choice(per_class[label]))))
    for label in buckets:
        rng.shuffle(buckets[label])

    selected, used_games = [], set()
    for label in (0, 1, 2):
        quota = N_EVAL_POSITIONS // 3 + (label < N_EVAL_POSITIONS % 3)
        count = 0
        for g_idx, step in buckets[label]:
            if g_idx in used_games:
                continue
            selected.append((g_idx, step))
            used_games.add(g_idx)
            count += 1
            if count >= quota:
                break
    if len(selected) < N_EVAL_POSITIONS:
        for label in (0, 1, 2):
            for g_idx, step in buckets[label]:
                if g_idx in used_games:
                    continue
                selected.append((g_idx, step))
                used_games.add(g_idx)
                if len(selected) >= N_EVAL_POSITIONS:
                    break
            if len(selected) >= N_EVAL_POSITIONS:
                break
    rng.shuffle(selected)
    if not selected:
        raise RuntimeError("No eligible evaluation positions; try reducing EDGE_EXCLUSION.")
    class_counts = Counter(board_label(test_games[g]["states"][t][TARGET_R, TARGET_C])
                           for g, t in selected)
    print(f"   selected {len(selected)} positions from distinct held-out games")
    print(f"   B3 class distribution: {dict(class_counts)}")
    if len(selected) < N_EVAL_POSITIONS:
        print("   WARNING: Fewer positions available than requested.")

    def run_steering(prefix, directions_batch, alpha):
        """Steer at the final prefix token; return full logits and L6 activations.

        Batching all controls avoids performing one forward pass per random vector.
        """
        batch = directions_batch.shape[0]
        inputs = prefix.repeat(batch, 1)
        captured = {}

        def steer(resid, hook):
            edited = resid.clone()
            edited[:, -1, :] += alpha * directions_batch.to(dtype=resid.dtype)
            return edited

        def capture(resid, hook):
            captured["l6"] = resid[:, -1, :].detach().cpu().numpy().copy()
            return resid

        with torch.no_grad():
            logits = model.run_with_hooks(
                inputs,
                fwd_hooks=[(HOOK5, steer), (HOOK6, capture)],
            )
        return logits[:, -1, :], captured["l6"]

    run_fields = [
        "game_idx", "step", "b3_label", "fraction", "kind", "control_id",
        "n_legal_moves", "base_l5_class", "new_l5_class",
        "base_l6_class", "new_l6_class", "base_l6_margin", "new_l6_margin",
        "l6_margin_shift", "skip_predicted_shift", "beyond_skip_shift",
        "kl_full", "kl_legal", "baseline_legal_mass", "new_legal_mass",
        "delta_legal_mass", "baseline_next_prob", "new_next_prob",
        "delta_next_prob", "baseline_next_rank", "new_next_rank",
        "baseline_top1_legal", "new_top1_legal",
    ]
    run_csv_path = OUTPUT_DIR / "all_interventions.csv"
    summary_data = {f: [] for f in FRACTIONS}
    baseline_legal_masses = []
    print("5. Running paired interventions and random controls...")

    with open(run_csv_path, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=run_fields)
        writer.writeheader()

        for position_idx, (g_idx, step) in enumerate(selected, start=1):
            game = test_games[g_idx]
            # Causal attention means future moves cannot affect last-token logits.
            assert step < max_model_tokens, (
                f"Probe step {step} exceeds max input index {max_model_tokens - 1}"
            )
            prefix = torch.tensor([game["tokens"][:step + 1]],
                                  dtype=torch.long, device=device)
            assert prefix.shape[1] <= max_model_tokens
            next_token = int(game["tokens"][step + 1])
            legal_ids = game["legal_next"][step]
            assert next_token in legal_ids
            assert legal_ids and len(set(legal_ids)) == len(legal_ids)
            b3_class = board_label(game["states"][step][TARGET_R, TARGET_C])

            with torch.no_grad():
                base_full_logits, base_cache = model.run_with_cache(
                    prefix,
                    names_filter=lambda name: name in (HOOK5, HOOK6),
                )
            base_logits = base_full_logits[0, -1, :]
            assert base_logits.numel() == 61, "All 61 logits are required!"
            base_lp = torch.log_softmax(base_logits.detach().to(torch.float64), dim=-1)
            base_metrics = experiment_metrics(base_logits, base_lp, legal_ids, next_token)
            base = {k: v[0].item() for k, v in base_metrics.items()}
            baseline_legal_masses.append(base["legal_mass"])

            h5 = base_cache[HOOK5][0, -1, :].detach()
            h6 = base_cache[HOOK6][0, -1, :].detach()
            h_norm = float(h5.norm().item())
            h5_np = h5.cpu().numpy()
            h6_np = h6.cpu().numpy()
            base_l6_margin = float(get_bw_margin(probes[6], h6_np)[0])
            base_l5_class = int(get_pred_class(probes[5], h5_np)[0])
            base_l6_class = int(get_pred_class(probes[6], h6_np)[0])

            for frac in FRACTIONS:
                alpha = float(frac * h_norm)
                real_logits, real_l6 = run_steering(prefix, w5[None, :], alpha)
                real_metrics = experiment_metrics(real_logits, base_lp, legal_ids, next_token)
                real_margin = float(get_bw_margin(probes[6], real_l6)[0])
                real_l5_vec = h5_np + alpha * w5_np
                real_l5_class = int(get_pred_class(probes[5], real_l5_vec)[0])
                real_l6_class = int(get_pred_class(probes[6], real_l6)[0])
                skip_prediction = float(alpha * np.dot(w6_raw, w5_np))
                real_shift = real_margin - base_l6_margin

                def write_record(kind, ctrl_id, l6_margin, skip, l5_class,
                                 l6_class, metrics, batch_index):
                    m = {k: v[batch_index].item() for k, v in metrics.items()}
                    writer.writerow({
                        "game_idx": g_idx, "step": step, "b3_label": b3_class,
                        "fraction": frac, "kind": kind, "control_id": ctrl_id,
                        "n_legal_moves": len(legal_ids),
                        "base_l5_class": base_l5_class, "new_l5_class": l5_class,
                        "base_l6_class": base_l6_class, "new_l6_class": l6_class,
                        "base_l6_margin": base_l6_margin,
                        "new_l6_margin": l6_margin,
                        "l6_margin_shift": l6_margin - base_l6_margin,
                        "skip_predicted_shift": skip,
                        "beyond_skip_shift": l6_margin - base_l6_margin - skip,
                        "kl_full": m["kl_full"], "kl_legal": m["kl_legal"],
                        "baseline_legal_mass": base["legal_mass"],
                        "new_legal_mass": m["legal_mass"],
                        "delta_legal_mass": m["legal_mass"] - base["legal_mass"],
                        "baseline_next_prob": base["next_prob"],
                        "new_next_prob": m["next_prob"],
                        "delta_next_prob": m["next_prob"] - base["next_prob"],
                        "baseline_next_rank": base["next_rank"],
                        "new_next_rank": m["next_rank"],
                        "baseline_top1_legal": bool(base["top1_is_legal"]),
                        "new_top1_legal": bool(m["top1_is_legal"]),
                    })
                    return m

                rm = write_record(
                    "real", -1, real_margin, skip_prediction,
                    real_l5_class, real_l6_class, real_metrics, 0,
                )

                random_margins, random_full_kls, random_legal_kls = [], [], []
                random_mass_deltas, random_next_deltas = [], []
                for start in range(0, N_RANDOM_CONTROLS, CONTROL_BATCH_SIZE):
                    ctrl_batch = control_directions[start:start + CONTROL_BATCH_SIZE]
                    rand_logits, rand_l6 = run_steering(prefix, ctrl_batch, alpha)
                    rand_metrics = experiment_metrics(rand_logits, base_lp, legal_ids, next_token)
                    rand_l6_margins = get_bw_margin(probes[6], rand_l6)
                    rand_skip = alpha * (rand_vectors[start:start + len(ctrl_batch)] @ w6_raw)
                    # Orthogonal vectors have no direct L5 B/W margin shift, but
                    # can still affect the three-way classification via Empty.
                    rand_l5_vecs = h5_np[None, :] + alpha * rand_vectors[
                        start:start + len(ctrl_batch)
                    ]
                    rand_l5_classes = get_pred_class(probes[5], rand_l5_vecs)
                    rand_l6_classes = get_pred_class(probes[6], rand_l6)
                    for j in range(len(ctrl_batch)):
                        cm = write_record(
                            "orthogonal_control", start + j,
                            float(rand_l6_margins[j]), float(rand_skip[j]),
                            int(rand_l5_classes[j]), int(rand_l6_classes[j]),
                            rand_metrics, j,
                        )
                        random_margins.append(float(rand_l6_margins[j]))
                        random_full_kls.append(float(cm["kl_full"]))
                        random_legal_kls.append(float(cm["kl_legal"]))
                        random_mass_deltas.append(float(cm["legal_mass"] - base["legal_mass"]))
                        random_next_deltas.append(float(cm["next_prob"] - base["next_prob"]))

                summary_data[frac].append({
                    "b3_label": b3_class,
                    "real_shift": real_shift,
                    "real_skip": skip_prediction,
                    "real_extra": real_shift - skip_prediction,
                    "rand_shifts": np.asarray(random_margins) - base_l6_margin,
                    "real_kl_full": float(rm["kl_full"]),
                    "rand_kl_full": np.asarray(random_full_kls),
                    "real_kl_legal": float(rm["kl_legal"]),
                    "rand_kl_legal": np.asarray(random_legal_kls),
                    "real_mass_delta": float(rm["legal_mass"] - base["legal_mass"]),
                    "rand_mass_deltas": np.asarray(random_mass_deltas),
                    "real_next_delta": float(rm["next_prob"] - base["next_prob"]),
                    "rand_next_deltas": np.asarray(random_next_deltas),
                    "l5_class_changed": real_l5_class != base_l5_class,
                    "l6_class_changed": real_l6_class != base_l6_class,
                    "real_gt_ctrl95_kl": float(rm["kl_full"]) > np.quantile(random_full_kls, 0.95),
                })

                if position_idx <= PRINT_EXAMPLES:
                    rand_shifts = np.asarray(random_margins) - base_l6_margin
                    ctrl_shift_mean, ctrl_shift_std = mean_sd(rand_shifts)
                    ctrl_kl_mean, ctrl_kl_std = mean_sd(random_full_kls)
                    print(
                        f"  P{position_idx} B3={b3_class} t={step:02d} "
                        f"a={frac:+.2f} | L6 shift {real_shift:+7.2f} "
                        f"(skip {skip_prediction:+7.2f}, extra {real_shift-skip_prediction:+7.2f}) "
                        f"| ctrls {ctrl_shift_mean:+6.2f}±{ctrl_shift_std:.2f} "
                        f"| full KL {rm['kl_full']:.6g} "
                        f"vs {ctrl_kl_mean:.6g}±{ctrl_kl_std:.6g}"
                    )

            if position_idx % 10 == 0 or position_idx == len(selected):
                print(f"   completed {position_idx}/{len(selected)} positions")

    print("6. Aggregating results across held-out positions...")
    summary_csv_path = OUTPUT_DIR / "summary_by_magnitude.csv"
    summary_fields = [
        "fraction", "n_positions", "mean_real_l6_shift", "std_real_l6_shift",
        "mean_skip_predicted_shift", "mean_beyond_skip_shift",
        "mean_control_l6_shift", "mean_abs_real_l6_shift",
        "mean_abs_control_l6_shift", "mean_full_kl_real", "mean_full_kl_control",
        "median_full_kl_real", "median_full_kl_control",
        "mean_legal_kl_real", "mean_legal_kl_control",
        "mean_abs_legal_mass_delta_real", "mean_abs_legal_mass_delta_control",
        "mean_abs_next_prob_delta_real", "mean_abs_next_prob_delta_control",
        "fraction_l5_class_flip", "fraction_l6_class_flip",
        "fraction_real_kl_gt_control_95pct",
    ]
    rows = []
    for frac in FRACTIONS:
        values = summary_data[frac]
        a = lambda key: np.asarray([x[key] for x in values], dtype=np.float64)
        all_control_shifts = np.concatenate([x["rand_shifts"] for x in values])
        all_control_full_kls = np.concatenate([x["rand_kl_full"] for x in values])
        all_control_legal_kls = np.concatenate([x["rand_kl_legal"] for x in values])
        all_control_mass_deltas = np.concatenate([x["rand_mass_deltas"] for x in values])
        all_control_next_deltas = np.concatenate([x["rand_next_deltas"] for x in values])
        row = {
            "fraction": frac,
            "n_positions": len(values),
            "mean_real_l6_shift": a("real_shift").mean(),
            "std_real_l6_shift": a("real_shift").std(ddof=1) if len(values)>1 else 0.,
            "mean_skip_predicted_shift": a("real_skip").mean(),
            "mean_beyond_skip_shift": a("real_extra").mean(),
            "mean_control_l6_shift": all_control_shifts.mean(),
            "mean_abs_real_l6_shift": np.abs(a("real_shift")).mean(),
            "mean_abs_control_l6_shift": np.abs(all_control_shifts).mean(),
            "mean_full_kl_real": a("real_kl_full").mean(),
            "mean_full_kl_control": all_control_full_kls.mean(),
            "median_full_kl_real": np.median(a("real_kl_full")),
            "median_full_kl_control": np.median(all_control_full_kls),
            "mean_legal_kl_real": a("real_kl_legal").mean(),
            "mean_legal_kl_control": all_control_legal_kls.mean(),
            "mean_abs_legal_mass_delta_real": np.abs(a("real_mass_delta")).mean(),
            "mean_abs_legal_mass_delta_control": np.abs(all_control_mass_deltas).mean(),
            "mean_abs_next_prob_delta_real": np.abs(a("real_next_delta")).mean(),
            "mean_abs_next_prob_delta_control": np.abs(all_control_next_deltas).mean(),
            "fraction_l5_class_flip": a("l5_class_changed").mean(),
            "fraction_l6_class_flip": a("l6_class_changed").mean(),
            "fraction_real_kl_gt_control_95pct": a("real_gt_ctrl95_kl").mean(),
        }
        rows.append(row)
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"   mean baseline legal-move probability mass: {np.mean(baseline_legal_masses):.5f}")
    print("\n Fraction | L6 shift (real) | Skip-only | Beyond skip | KL real/ctrl | "
          "|Delta legal mass| real/ctrl | L5 flips | Real KL > ctrl 95th")
    print("-" * 127)
    for r in rows:
        print(
            f" {r['fraction']:+8.2f} | "
            f"{r['mean_real_l6_shift']:+15.3f} | "
            f"{r['mean_skip_predicted_shift']:+9.3f} | "
            f"{r['mean_beyond_skip_shift']:+11.3f} | "
            f"{r['mean_full_kl_real']:.5g}/{r['mean_full_kl_control']:.5g} | "
            f"{r['mean_abs_legal_mass_delta_real']:.5g}/"
            f"{r['mean_abs_legal_mass_delta_control']:.5g} | "
            f"{r['fraction_l5_class_flip']:.0%} | "
            f"{r['fraction_real_kl_gt_control_95pct']:.0%}"
        )
    print(f"\nSaved per-run data: {run_csv_path}")
    print(f"Saved aggregate summary: {summary_csv_path}")
    print("\nNote: The next move was chosen randomly among legal moves; its")
    print("probability/rank is a diagnostic, not a unique ground-truth best move.")
    print("A probe margin shift can arise from residual identity carry alone;")
    print("use beyond-skip effects and behavioral metrics to assess stronger claims.")


if __name__ == "__main__":
    main()
