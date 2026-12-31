"""Checks Lemma 1, Theorem 1 and examples (a), (b) and (d) of Section 4.2.
Usage: python verify_all.py [--quick]   (quick skips the exhaustive searches, ~1 min; full ~15 min)."""
import sys, subprocess, itertools
import vb_check as V
from vb_verify import proof_step, bbar
quick = "--quick" in sys.argv
print("1. Lemma 1, 20,000 random multi-block profiles (integer values):")
for r in ("prorata", "priority"):
    w, _ = V.lemma_check(r); print(f"   {r}: worst payoff change from truncating = {w:.4f}")
print("2. Lemma 1 fails under priority (value 5.5): ", end="")
prof = {'h': [(0, 2, 7.0)], 'g': [(0, 2, 6.0)], 'k': [(0, 3, 5.0)]}
_, _, u = V.outcome(prof, [5.5], 10, [0], "priority"); p2 = dict(prof); p2['h'] = [(0, 2, 5.0)]
_, _, u2 = V.outcome(p2, [5.5], 10, [0], "priority")
print(f"bid at 7 earns {u['h']:.2f}; truncated to 5 earns {u2['h']:.2f}")
print("3. Theorem 1(ii), deviation step, random value-bounded profiles with an inferior winner:")
for r in ("prorata", "priority"):
    t, f = proof_step(r); print(f"   {r}: {t} profiles, failures {f}")
print("4. Example (d), no quantity cap, v=(6.5, 5.2): ", end="")
prof = {0: [(0, 7, 6.0)], 1: [(0, 7, 6.0)]}; _, _, u = V.outcome(prof, [6.5, 5.2], 7, [1, 0], "prorata")
dev = dict(prof); dev[0] = [(0, 7, 6.0), (0, 1, 6.0)]; _, _, u2 = V.outcome(dev, [6.5, 5.2], 7, [1, 0], "prorata")
print(f"competitive payoff {u[0]:.2f}; inflating to 8 units earns {u2[0]:.2f}")
def is_ne_capped(prof, v, L, tie, players):
    M = len(v); blocks = [(q, float(b)) for q in range(1, L+1) for b in range(0, L+1)]
    per_alt = [[]] + [[b] for b in blocks] + [list(c) for c in itertools.combinations(blocks, 2) if c[0][0]+c[1][0] <= L]
    _, P, u = V.outcome(prof, v, L, tie, "prorata")
    for h in players:
        for combo in itertools.product(range(len(per_alt)), repeat=M):
            dev = dict(prof); dev[h] = [(a, q, b) for a in range(M) for q, b in per_alt[combo[a]]]
            if V.outcome(dev, v, L, tie, "prorata")[2][h] > u[h] + 1e-9: return False, P
    return True, P
print("5. Theorem 1(i), equilibria checked against every deviation with up to two blocks per alternative (cap enforced):")
cases = [("competitive", {0: [(0, 7, 6.0)], 1: [(0, 7, 6.0)]}, [6.5, 5.2], [0]),
         ("competitive, n=3", {0: [(0, 7, 6.0)], 1: [(0, 7, 6.0)], 2: [(0, 7, 6.0)]}, [6.7, 3.0], [0]),
         ("Cournot-level split bids", {0: [(0, 2, 6.0), (0, 5, 4.0)], 1: [(0, 2, 6.0), (0, 5, 4.0)]}, [6.0, 3.0], [0, 1])]
for name, prof, v, pl in (cases[:1] if quick else cases):
    for tie in ([1, 0], [0, 1]):
        ok, P = is_ne_capped(prof, v, 7, tie, pl); print(f"   {name}, v={v}, ties to {'inferior' if tie[0]==1 else 'best'}: NE={ok}, price={P}")
if not quick:
    print("6. Theorem 1(ii) and examples (a) and (b), exhaustive single-block searches (value-bounded bids, pro rata, ties favor inferior; L=6 with v=(9, 7) violates R1 on purpose):")
    for L, v in [(7, "6,3"), (7, "6,4.5"), (7, "6,5"), (9, "8,5"), (6, "9,7")]:
        print("   " + subprocess.run([sys.executable, "vb_search.py", str(L), v], capture_output=True, text=True).stdout.strip())
