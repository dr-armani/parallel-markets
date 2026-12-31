# Replication code

Collective Choice without Voting: Parallel Markets with Bonding Curves  
Daniel Armani, Texas Blockchain Center LLC, Austin, Texas, USA, daniel.armani@texasbc.org

Computational checks and figures for the paper on Parallel Markets and its supplement.

## Requirements

Python 3.10 or later, NumPy 2.0 or later and, for the figures only, Matplotlib 3.5 or later (`pip install -r requirements.txt`). The results in `checks_output.txt` were produced with Python 3.13.18 and NumPy 2.5.3 on Linux. The figures were drawn with Matplotlib 3.11.2.

## How to run

    python run_all_checks.py     # all checks, about two minutes; overwrites checks_output.txt
    python figures.py            # Figures 1 to 7, written to the folder figures

Run both from this folder. Every script can also be run on its own. A script stops with an error if a check fails, and `run_all_checks.py` reports the exit code of each script (0 means that all checks passed). Running times in the log vary between machines. All other output should be identical.

## Scripts

| Script | Results checked | Random seed |
|---|---|---|
| `verify_all.py` (uses `vb_check.py`, `vb_verify.py`, `vb_search.py`) | Lemma 1; Theorem 1(i) and (ii); examples (a), (b), (d) of Section 4.2 | 1 (Lemma 1), 5 (Theorem 1(ii)) |
| `price_check.py` | Theorem 1(iii) | 9 |
| `priority_check.py` | Example (c) of Section 4.2 | none |
| `capture_check.py` | Proposition 3; example (c) with different floats | none |
| `pcea_reference.py` | Reference implementation of the auction; Section S2; Propositions S1 to S3 | 20261205, 7 and 11 |
| `curve_check.py` | Theorem 2; Theorem 4 and Corollary 2 for small orders; Lemma 4; Proposition 4(iii); Theorem 5; Corollary 3; Proposition 5; Section 9 | 3 |
| `curve_trading_check.py` | Lemma 3; Theorem 2(iii); Theorem 4 and Corollary 2 with every order paid along the curve; orders of finite size in Section 7.2; capture figures of Section 9 | 11 |
| `sequential_check.py` | Theorem 3, by backward induction, also for other orders of ties | 4 |
| `primary_check.py` | Theorem 6; Remark 1; Appendices B and C | 11 |
| `figures.py` | Figures 1 to 7; asserts each geometric claim made in the captions | none |

All checks of the auction satisfy R1 (the price cap `kappa*L` is above every value), except example (b) with `v=(9, 7)` and `L=6`, which shows what happens when R1 fails.

## Notation

| Paper | Code |
|---|---|
| float ℓ | `L` in the auction scripts |
| share unit δ | grid step, 1 in most checks |
| slope of the auction schedule σ | `kappa`, 1 in most checks |
| load ratio θ | `v/L` |
| K(n, θ) | `n/(n-1-v/L)` |
| curve f(s) = a s^d + b | `a`, `b`, `d` in `curve_check.py` and `curve_trading_check.py`; `alpha`, `beta`, `k` in `primary_check.py` |
| L(s) = s f(s) - F(s) | `L` in `curve_check.py` and `curve_trading_check.py`; `Phi` in `primary_check.py` |
| slippage μ(b) | `mu` |

These programs test the statements in finite or randomly drawn cases. They do not replace the proofs. The reference implementation is a research artifact and has not been audited for production use.
