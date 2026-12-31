"""Example (c) of Section 4.2: a low price is an equilibrium under price priority and is broken under pro-rata rationing (R2)."""
import itertools, vb_check as V
def is_ne(prof, v, L, rule, players):
    blocks = [(q, float(b)) for q in range(1, L+1) for b in range(0, L+1)]
    cands = [[]] + [[b] for b in blocks] + [list(c) for c in itertools.combinations(blocks, 2) if c[0][0]+c[1][0] <= L]
    _, P, u = V.outcome(prof, v, L, [0], rule)
    for h in players:
        for c in cands:
            dev = dict(prof); dev[h] = [(0, q, b) for q, b in c]
            if V.outcome(dev, v, L, [0], rule)[2][h] > u[h] + 1e-9: return False, P, c
    return True, P, None
L = 28
prof = {0: [(0, 2, 6.0), (0, L-2, 4.0)], 1: [(0, 2, 6.0), (0, L-2, 4.0)]}
for rule in ("priority", "prorata"):
    print(rule, is_ne(prof, [6.0], L, rule, [0]))
