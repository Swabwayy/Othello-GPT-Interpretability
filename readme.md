# Othello-GPT Interpretability: Probing and Steering Board-State Information

This repository contains a single-square mechanistic interpretability study of **Othello-GPT**, a transformer trained to predict the next move in a game of Othello from a sequence of previous moves. The model receives move tokens, **not an explicit board matrix**. We study whether information about one square can be recovered from its internal activations and what happens when we intervene on a direction associated with that square's color.

The target is **C2**, corresponding to zero-indexed board-array position **`[2, 1]`** in the simulator (letters designate rows and numbers designate columns). Some script comments and the historical `othello_b3_results/` directory call this square "B3" using a different coordinate convention; **the array index `[2, 1]` is the same in both experiments**.

## Research questions

1. **Linear decodability:** Can a simple classifier infer whether C2 is empty, owned by the next player, or owned by the opponent from activations at different transformer layers?
2. **Intervention and behavioral sensitivity:** Can we steer activations along a learned Black-versus-White direction, and how does that affect downstream representations and the model's next-move distribution?

## Main findings

- **Linear probing:** The two parity-specific probes combined reach **99.88% held-out accuracy at Layer 5** on 9,200 evaluated positions (11 errors), compared with a **47.42%** majority-class baseline. Occupied-square accuracy at Layer 5 is **99.77%**.
- **Activation steering:** At intervention fraction `+0.20`, the mean **Layer 6 Black-minus-White probe-margin shift** is **+51.10**, versus **-0.39** for the orthogonal random controls. The residual identity path alone predicts **+71.40**; the difference indicates that computations in Layer 6 attenuate this shift on average.
- **Model outputs:** For the same `+0.20` intervention, mean **full-vocabulary KL divergence** is **0.00690** (controls: **0.000192**), but the median is only **0.000130**. Behavioral sensitivity is therefore highly position-dependent.

These findings distinguish three related ideas: **information is decodable**, **a probe-associated direction is manipulable**, and **the model's predictions can be affected**. They do **not** show that editing this direction makes the model behave exactly as if C2 had changed color on a counterfactual board.

## Repository contents

```text
.
├── probe.py                         # Parity-specific linear probes, Layers 0–7
├── intervention.py                  # Layer 5 steering, Layer 6 analysis, controls
├── plot_othello_results.py          # Reads CSV files and regenerates figures
├── othello_utils.py                 # External Othello helper code
├── othello_engine_utils.py          # External Othello board simulator
├── dual_parity_probe_results.csv    # Linear probe results
├── othello_b3_results/              # Historical folder name; target is C2
│   ├── all_interventions.csv        # Per-position, per-fraction measurements
│   └── summary_by_magnitude.csv     # Aggregated intervention results
├── othello_figures/                 # Seven PNG visualizations
├── diagnose_simulator.py            # Simulator diagnostics / development aid
├── checkpoint/                      # Earlier exploratory material
├── requirements.txt
└── README.md
```

## Installation

Use **Python 3.10** (the environment used during development) or another compatible Python version. A GPU is helpful for the model runs, though the plotting script does not need one.

```bash
git clone https://github.com/Swabwayy/Othello-GPT-Interpretability.git
cd Othello-GPT-Interpretability
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Note:** The first experiment run may download the pretrained `othello-gpt` checkpoint through TransformerLens and needs an internet connection. The versions in `requirements.txt` are dependency names rather than an exact lockfile, so numerical reproduction across different software versions is not guaranteed.

## Running the experiments

Run commands from the **repository root**. The scripts use `SEED = 42`.

### 1. Linear probing

```bash
python probe.py
```

- Generates 1,000 accepted sequences with **59 disc placements** each.
- Uses an **80/20 split by game** and evaluates token positions **5–50**.
- Trains separate **even-index** and **odd-index** three-class logistic-regression probes at each of eight transformer blocks.
- Predicts **Empty / Mine / Theirs**, relative to the **actual player who will move next**.
- Writes **`dual_parity_probe_results.csv`**.

### 2. Activation interventions

```bash
python intervention.py
```

- Independently generates 1,000 legal games that have at least **30 placements**, retaining the full game record for ground truth. Model inputs are limited to the checkpoint's **59-token context**.
- Trains three-class **Empty / Black / White** probes at Layers **4, 5, and 6**, using odd-indexed positions.
- Applies a signed edit at the final token's Layer 5 residual stream: `h_edit = h + f * ||h|| * w`, where `w` is the normalized Black-minus-White probe direction.
- Tests fractions **-0.20, -0.10, -0.05, +0.05, +0.10, +0.20** on **60 held-out positions**, with **30 orthogonal random controls** per position and fraction.
- Saves **`othello_b3_results/all_interventions.csv`** and **`othello_b3_results/summary_by_magnitude.csv`**.

In both scripts, **forced passes are handled by the simulator**. No explicit pass token is added to the recorded moves; two consecutive placements can therefore belong to the same player. Neither experiment filters out games with forced passes.

### 3. Regenerate the plots

```bash
python plot_othello_results.py
```

This step **does not rerun Othello-GPT**. It reads the committed CSV files and creates seven PNGs in `othello_figures/`, including probe accuracy, parity comparisons, Layer 6 propagation, full-vocabulary KL divergence, class flips, legal-move probability changes, and position-specific sensitivity.

## How to interpret the behavioral metrics

- **Full-vocabulary KL:** Divergence between baseline and intervened predictions across **all 61 output tokens** (60 move-square tokens and one reserved pass token).
- **Legal-move KL:** Divergence after restricting both distributions to moves legal on the **original** board and renormalizing.
- **Legal-move probability mass:** Total model probability assigned to moves the simulator considers legal on the original board.
- **Layer 6 probe margin:** Difference between the Layer 6 probe's Black and White classification scores. A shift in this score is **not the same thing** as a verified change in the model's internal board state.

The probe study and intervention study use **different label conventions and sampling procedures**. Their respective probe accuracies are not a controlled, direct comparison.

## Prior work and code attribution

This work builds on:

- Li et al. (2023), [*Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task*](https://arxiv.org/abs/2210.13382).
- Nanda, Lee, and Wattenberg (2023), [*Emergent Linear Representations in World Models of Self-Supervised Sequence Models*](https://aclanthology.org/2023.blackboxnlp-1.2/).

The Othello helper files (`othello_utils.py`, `othello_engine_utils.py`) were sourced from [adamkarvonen/chess_llm_interpretability](https://github.com/adamkarvonen/chess_llm_interpretability). The latter file identifies earlier source code from [likenneth/othello_world](https://github.com/likenneth/othello_world). **These helpers are not original contributions of this project.** Please preserve the applicable upstream license notices and attribution if redistributing the code.

## Scope and limitations

This is a **single-square study**, not a full reconstruction of Othello-GPT's internal computational circuits. A linear probe can recover a feature without showing that the transformer actually uses that exact feature for next-move prediction. Likewise, a successful intervention can affect correlated features. The experiments measure downstream probe responses and changes in output probabilities; they do not evaluate move legality against a specifically constructed **counterfactual board** in which C2 has been changed. Results are descriptive and were obtained with fixed seeds and the stated data-selection procedure.


## Acknowledgments and Third-Party Code

This project builds on the Othello-GPT interpretability
research of Li et al. (2023) and Nanda et al. (2023). The original copyright and license notices for the redistributed simulator utilities are preserved in third_party_licenses/.

The Othello simulator utilities (`othello_utils.py` and
`othello_engine_utils.py`) were obtained from:

Adam Karvonen:
https://github.com/adamkarvonen/chess_llm_interpretability

The Othello engine implementation originates from
Kenneth Li and collaborators:
https://github.com/likenneth/othello_world

These utilities are used for legal-move generation,
board-state tracking, and experimental evaluation.

The probing, intervention, and visualization scripts
implement the experiments described in this repository.