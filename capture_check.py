"""Effect of the size of the float on example (c), and Proposition 3 (capture in the auction)."""
import itertools, vb_check as V
# (c) Cournot-level split profile: equilibrium with small float (L=7), not with large float (L=28)
for L in (7, 28):
    prof = {0: [(0, 2, 6.0), (0, L-2, 4.0)], 1: [(0, 2, 6.0), (0, L-2, 4.0)]}
    _, P, u = V.outcome(prof, [6.0, 3.0], L, [1, 0], "prorata")
    dev = dict(prof); dev[0] = [(0, L, 5.0)]
    _, P2, u2 = V.outcome(dev, [6.0, 3.0], L, [1, 0], "prorata")
    print(f"Example (c): L={L}: split profile price {P}, payoff {u[0]:.2f}; deviation 'L at 5' -> price {P2}, payoff {u2[0]:.2f}")
# (d) capture cost: outsiders play the competitive profile; agent A (no stake) minimizes the loss of making j win
def capture(v, L, n, tie):
    best = max(range(len(v)), key=lambda i: v[i]); j = 1 - best
    prof = {h: [(best, L, float(int(v[best])))] for h in range(n)}
    _, Pstar, _ = V.outcome(prof, v, L, tie, "prorata")
    blocks = [(q, float(b)) for q in range(1, L+1) for b in range(0, L+1)]
    cands = [[blk] for blk in blocks] + [list(c) for c in itertools.combinations(blocks, 2) if c[0][0]+c[1][0] <= L]
    best_loss = None
    for c in cands:
        p = dict(prof); p['A'] = [(j, q, b) for q, b in c]
        w, P, u = V.outcome(p, v, L, tie, "prorata")
        if w == j:
            loss = -u['A']
            if best_loss is None or loss < best_loss: best_loss, arg = loss, (c, P)
    xs = Pstar  # kappa = 1
    lo = xs*(Pstar - v[j]); hi = (xs+1)*(Pstar+1-v[j])
    return Pstar, best_loss, arg, lo, hi
for v, tie in [([6.0, 4.0], [1, 0]), ([6.0, 4.0], [0, 1]), ([8.0, 5.5], [1, 0]), ([8.0, 5.5], [0, 1])]:
    Pstar, loss, arg, lo, hi = capture(v, 10, 2, tie)
    print(f"Proposition 3: v={v} ties {'favor j' if tie[0]==1 else 'favor best'}: P*={Pstar}; min loss to impose j = {loss:.2f} via {arg[0]} at price {arg[1]}; "
          f"bounds [{lo:.2f}, {hi:.2f}]")
