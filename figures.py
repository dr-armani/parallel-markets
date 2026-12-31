"""Draws Figures 1 to 7 of the paper. Every geometric claim made in a caption is asserted before plotting.
Usage: python figures.py [output folder]   (default: figures; needs Matplotlib)"""
import os, sys
import numpy as np, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"; os.makedirs(OUT, exist_ok=True)
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.linewidth": .8, "pdf.fonttype": 42})
INK, MUT, B, A, G, V = "#191919", "#666666", "#257de0", "#f47230", "#00966f", "#c98500"
def save(fig, n, **k):
    fig.tight_layout(**k)
    for e, d in (("png", 400), ("pdf", 100)): fig.savefig(f"{OUT}/fig{n}.{e}", dpi=d)
    plt.close(fig)
def dot(ax, x, y, m="o", s=7, c=INK): ax.plot(x, y, m, ms=s, mfc=c, mec="white", mew=1.3, zorder=6, clip_on=False)
def arrow(ax, p, q, c=INK, **k): ax.annotate("", xy=q, xytext=p, zorder=5, arrowprops=dict(arrowstyle="-|>", color=c, lw=k.pop("lw", 1.2), shrinkA=0, shrinkB=0, mutation_scale=10, **k))
panel = lambda ax, s: ax.set_title(s, loc="left", fontsize=10)
def linear(a, b): return (lambda s: a*s + b), (lambda s: a*s*s/2 + b*s), (lambda s: a*s*s/2)     # f, F, L

# ---------- Fig 1: three alternatives on a common curve
f = lambda s: .55*s*s + .62; S = [1., 1.6, 2.]; s = np.linspace(0, 2.6, 300); prev = 0
fig, ax = plt.subplots(figsize=(5.6, 3.1))
for x, c in zip(S, (G, A, B)):
    u = np.linspace(prev, x, 80); ax.fill_between(u, 0, f(u), color=c, alpha=.28, lw=0); prev = x
    ax.plot([0, x], [f(x)]*2, color=c, lw=1.3, ls=(0, (4, 2))); ax.plot([x, x], [0, f(x)], color=c, lw=1.3); dot(ax, x, f(x))
ax.plot(s, f(s), color=INK, lw=2); ax.text(2.42, f(2.42) - .32, "curve $f(s)$", va="center")
ax.set_xlim(0, 2.85); ax.set_ylim(0, 4.1); ax.tick_params(length=0)
ax.set_xticks([0] + S, ["0", "$S_0=s_0^*$", "$s_i^*$", "$s_k^*$"]); ax.set_yticks([f(x) for x in S] + [.62], ["$p_0^*$", "$p_i^*$", "$p_k^*$", "$f(0)$"])
ax.set_xlabel("Conditional shares outstanding, $s$"); ax.set_ylabel("Price"); save(fig, 1)

# ---------- Fig 2: equilibrium and rent (linear curve)
f, F, L = linear(1., .3); val = lambda s, Y: (F(s) + Y)/s; S0, sk = 1., 1.7; Y0, Yk = L(S0), L(sk); s = np.linspace(.42, 2.55, 400)
for Y, x in ((Y0, S0), (Yk, sk)): assert abs(val(x, Y) - f(x)) < 1e-12 and (val(s, Y) >= val(x, Y) - 1e-12).all()
u = np.linspace(S0, sk, 20001); area = np.trapezoid(f(sk) - f(u), u); assert abs(area - np.trapezoid((u - S0)*1., u)) < 1e-9            # rent (11)
fig, ax = plt.subplots(figsize=(5.6, 3.5)); ax.fill_between(u, f(u), f(sk), color=B, alpha=.18, lw=0)
ax.plot(s, f(s), color=INK, lw=2); ax.plot(s, val(s, Yk), color=B, lw=2); ax.plot(s, val(s, Y0), color=A, lw=2, ls=(0, (5, 2)))
for x in (S0, sk): ax.plot([x, x], [0, f(x)], color=MUT, lw=.7, ls=":"); ax.plot([0, x], [f(x)]*2, color=MUT, lw=.7, ls=":"); dot(ax, x, f(x))
ax.text(2.57, f(2.55) - .03, "curve $f(s)$", va="center"); ax.text(2.57, val(2.55, Yk) - .02, "$v_k(s)$", va="center"); ax.text(2.57, val(2.55, Y0), "$v_0(s)$", va="center")
ax.text(1.2, 1.82, "rent", ha="center", va="center", fontsize=9.5)
ax.set_xlim(0, 2.95); ax.set_ylim(0, 3.3); ax.set_xticks([S0, sk], ["$S_0=s_0^*$", "$s_k^*$"]); ax.set_yticks([f(S0), f(sk)], ["$p_0^*$", "$p_k^*$"])
ax.tick_params(length=0); ax.set_xlabel("Conditional shares outstanding, $s$"); ax.set_ylabel("Price or value per share"); save(fig, 2)

# ---------- Fig 3: adjustment in one market
st = 1.5; Y = L(st); v = lambda s: val(s, Y); s = np.linspace(.5, 2.6, 400)
assert (v(s[s < st - .01]) > f(s[s < st - .01])).all() and (v(s[s > st + .01]) < f(s[s > st + .01])).all()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 3.0)); panel(ax, "(a) Direction of trade"); panel(bx, "(b) Gain from moving the supply to $s'$")
ax.plot(s, f(s), color=INK, lw=2); ax.plot(s, v(s), color=B, lw=2); ax.plot([st, st], [0, f(st)], color=MUT, lw=.7, ls=":"); ax.plot([0, st], [f(st)]*2, color=MUT, lw=.7, ls=":"); dot(ax, st, f(st))
for p, q in ((.62, .95), (1.0, 1.33), (2.45, 2.12), (2.05, 1.72)): arrow(ax, (p, f(p) - .17), (q, f(q) - .17), G if q > p else A, lw=1.6)
ax.text(.82, 1.56, "traders buy\n($v_j>f$)", fontsize=9, ha="center", va="center"); ax.text(2.25, 1.45, "holders sell\n($v_j<f$)", fontsize=9, ha="center", va="center")
ax.text(2.62, f(2.6), "$f(s)$", va="center"); ax.text(2.62, v(2.6), "$v_j(s)$", va="center"); ax.set_xlim(.3, 3.0); ax.set_ylim(.4, 3.1)
ax.set_xticks([st], ["$s_j^*$"]); ax.set_yticks([f(st)], ["$p_j^*$"]); ax.tick_params(length=0); ax.set_xlabel("Supply, $s$"); ax.set_ylabel("Price or value per share")
gain = lambda t, s, h: (s - h)*(v(s) - v(t))                                                   # equation (10) less h v_j(s)
for s0, h, c, ls, lab in ((.8, 0, B, "-", "outsider"), (2.3, 1., A, (0, (6, 2)), "incumbent, holding $h$"), (2.3, .3, G, (0, (2, 1.2)), "incumbent, small holding $h'$")):
    t = np.linspace(max(s0 - h, .75), 2.62, 4000); g = gain(t, s0, h); best = max(st, s0 - h); assert abs(t[g.argmax()] - best) < 1e-3
    bx.plot(t, g, color=c, lw=2, ls=ls, label=lab); dot(bx, best, gain(best, s0, h), c=c); dot(bx, s0, 0, "s", 6, c if h != .3 else A)
bx.axhline(0, color=MUT, lw=.7); bx.plot([st, st], [-.045, .245], color=MUT, lw=.7, ls=":"); bx.plot([2., 2.], [-.045, .153], color=MUT, lw=.7, ls=":")
bx.set_xlim(.7, 2.75); bx.set_ylim(-.24, .29); bx.legend(loc="lower left", fontsize=8.5, frameon=False, handlelength=2.6, borderpad=.1, labelspacing=.3); bx.set_xticks([.8, st, 1.96, 2.36], ["$s_a$", "$s_j^*$", "$s_b-h'$", "$s_b$"]); bx.set_yticks([0]); bx.tick_params(length=0)
bx.set_xlabel("New supply, $s'$"); bx.set_ylabel("Change in wealth"); save(fig, 3, w_pad=1.6)

# ---------- Fig 4: stable states
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 3.45), gridspec_kw=dict(width_ratios=[1, 1.05])); panel(ax, "(a) Losing alternative $j$"); panel(bx, "(b) Two alternatives")
sj, sk = 1.2, 1.7; Yj = L(sj); v = lambda s: val(s, Yj); lo = sj*sj/sk; assert lo < sj and abs(v(lo) - v(sk)) < 1e-12        # linear curve: the two roots multiply to s_j*^2
s = np.linspace(.42, 2.2, 400); ax.axvspan(lo, sk, color=B, alpha=.13, lw=0); ax.plot(s, f(s), color=INK, lw=1.4); ax.plot(s, v(s), color=A, lw=2)
ax.plot([.3, sk], [v(sk)]*2, color=MUT, lw=.8, ls=":"); dot(ax, sj, f(sj)); dot(ax, lo, v(lo), c=A, s=6); dot(ax, sk, v(sk), c=A, s=6)
ax.text((lo + sk)/2, .30, "stable", ha="center", va="center", fontsize=9); ax.text((.3 + lo)/2, .30, "not stable:\noutsider\npushes $j$\npast $k$", ha="center", fontsize=8.5, va="center"); ax.text(2.07, .30, "$j$ would\nwin", ha="center", fontsize=8.5, va="center")
ax.text(1.96, 2.38, "$f(s)$", ha="right", va="center"); ax.text(2.22, v(2.2), "$v_j(s)$", va="center"); ax.set_xlim(.3, 2.5); ax.set_ylim(0, 2.55)
ax.set_xticks([lo, sj, sk], [r"$\underline{s}_j$", "$s_j^*$", "$s_k^*$"]); ax.set_yticks([v(sk)], ["$v_j(s_k^*)$"]); ax.tick_params(length=0); ax.set_xlabel("Supply of $j$, $s_j$"); ax.set_ylabel("Price or value per share")
S0, sk = 1., 1.6; Yv = np.array([L(S0), L(sk)]); lo = S0*S0/sk; top = 2.35
def wealth(x, t, h):                                                    # final wealth after trade t from state x; ties go to the status quo
    z = np.array(x) + t; w = int(z[1] > z[0] + 1e-12); return (h + t[w])*val(z[w], Yv[w]) - (F(z[w]) - F(x[w]))
bx.fill([0, top, 0], [0, top, top], color=B, alpha=.10, lw=0); bx.fill([0, top, top], [0, 0, top], color=A, alpha=.10, lw=0); bx.plot([0, top], [0, top], color=MUT, lw=.9)
for p, q, h in (((.38, .75), (.38, 1.57), 0), ((.80, 1.0), (.80, 1.57), 0), ((1.0, 1.0), (1.0, 1.55), 0), ((1.28, .55), (1.28, 1.57), 0), ((1.5, .8), (1.5, 1.57), 0),
                ((.75, 2.2), (.75, 1.64), .7), ((1.35, 2.2), (1.35, 1.64), .7), ((2.2, .7), (1.75, .7), .5), ((2.2, 1.25), (1.75, 1.25), .5)):
    e = (p[0], sk) if q[1] in (1.57, 1.55, 1.64) else q; t = np.array(e) - np.array(p)          # arrows end just before the stable line for legibility
    assert (t >= -h).all() and wealth(p, t, h) > wealth(p, np.zeros(2), h) + 1e-6; arrow(bx, p, q)
p = np.array([.40, sk]); t = np.array([sk + .01 - p[0], 0]); assert p[0] < lo and wealth(p, t, 0) > 0
for x in (.63, 1., 1.59): assert wealth((x, sk), np.array([sk + .01 - x, 0]), 0) <= 0           # stable to the right of the lower limit
bx.annotate("", xy=(1.69, 1.61), xytext=(.42, 1.63), arrowprops=dict(arrowstyle="-|>", color=A, lw=1.4, ls=(0, (4, 2)), connectionstyle="arc3,rad=-.33", mutation_scale=10), zorder=7)
bx.plot([lo, sk], [sk, sk], color=INK, lw=4, solid_capstyle="butt", zorder=4); bx.plot([lo, lo], [0, sk], color=MUT, lw=.7, ls=":"); bx.plot([0, lo], [sk, sk], color=MUT, lw=.7, ls=":"); bx.plot([sk, sk], [0, sk], color=MUT, lw=.7, ls=":")
dot(bx, S0, sk, s=8); dot(bx, S0, S0, "s", 7, MUT); bx.text(.12, 2.2, "$k$ wins", fontsize=9); bx.text(1.95, .12, "0 wins", fontsize=9)
bx.set_xlim(0, top); bx.set_ylim(0, top); bx.set_xticks([lo, S0, sk], [r"$\underline{s}_0$", "$s_0^*$", "$s_k^*$"]); bx.set_yticks([S0, sk], ["$S_0$", "$s_k^*$"]); bx.tick_params(length=0)
bx.set_xlabel("Supply of the status quo, $s_0$"); bx.set_ylabel("Supply of $k$, $s_k$"); save(fig, 4, w_pad=1.4)

# ---------- Fig 5: cost of capture as areas
f, F, L = linear(1., .3); si, sk = 1.1, 1.7; D = L(sk) - L(si); R = (sk - si)*f(sk) - (F(sk) - F(si)); y = np.linspace(f(si), f(sk), 4001); inv = lambda p: p - .3
assert abs(np.trapezoid(inv(y), y) - D) < 1e-6 and abs(si*(f(sk) - f(si)) - (D - R)) < 1e-12          # areas left of the curve: loss = rectangle + rent
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 3.0)); panel(ax, "(a) Loss, cost and rent"); panel(bx, "(b) One order of $b$ shares"); s = np.linspace(.0, 2.05, 200)
ax.fill_between([0, si], f(si), f(sk), color=A, alpha=.30, lw=0); ax.fill_betweenx(y, si, inv(y), color=B, alpha=.28, lw=0); ax.plot(s, f(s), color=INK, lw=2)
ax.plot([si, si], [0, f(sk)], color=MUT, lw=.8, ls=":"); ax.plot([sk, sk], [0, f(sk)], color=MUT, lw=.8, ls=":"); ax.plot([0, sk], [f(sk)]*2, color=MUT, lw=.8, ls=":"); ax.plot([0, si], [f(si)]*2, color=MUT, lw=.8, ls=":")
dot(ax, si, f(si)); dot(ax, sk, f(sk)); ax.text(si/2, (f(si) + f(sk))/2, "$C_i(1)$", ha="center", va="center"); ax.annotate("$R(s_i^*,s_k^*)$", xy=(1.26, 1.83), xytext=(1.12, 2.22), ha="center", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=MUT, lw=.7))
ax.text(1.88, f(2.05) - .02, "$f(s)$", ha="right"); ax.set_xlim(0, 2.1); ax.set_ylim(0, 2.45); ax.set_xticks([si, sk], ["$s_i^*$", "$s_k^*$"]); ax.set_yticks([f(si), f(sk)], ["$p_i^*$", "$p_k^*$"]); ax.tick_params(length=0)
ax.set_xlabel("Supply of $i$"); ax.set_ylabel("Price")
b = .42; mu = b*f(sk) - (F(sk) - F(sk - b)); assert abs(mu/b - b/2) < 1e-12; x = np.linspace(sk - b, sk, 50); vi = (F(sk) + L(si))/sk; assert f(sk) - mu/b > vi               # selling this order pays
bx.fill_between(x, 0, f(x), color=G, alpha=.25, lw=0); bx.fill_between(x, f(x), f(sk), color=V, alpha=.45, lw=0); bx.plot(s, f(s), color=INK, lw=2)
bx.plot([sk - b]*2, [0, f(sk)], color=MUT, lw=.8, ls=":"); bx.plot([sk, sk], [0, f(sk)], color=MUT, lw=.8, ls=":"); bx.plot([.8, sk], [f(sk)]*2, color=MUT, lw=.8, ls=":"); bx.plot([.8, 2.05], [vi]*2, color=A, lw=1.2, ls=(0, (5, 2)))
dot(bx, sk, f(sk)); bx.text(sk - b/2, .72, "paid to\nthe seller", ha="center", va="center", fontsize=9); bx.annotate(r"$b\,\mu(b)$", xy=(1.38, 1.88), xytext=(1.12, 2.22), ha="center", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=MUT, lw=.7))
bx.text(2.07, vi, "$v_i(s_k^*)$", va="center"); bx.text(2.07, f(2.05), "$f(s)$", va="center"); bx.set_xlim(.8, 2.45); bx.set_ylim(0, 2.45); bx.set_xticks([sk - b, sk], ["$s_k^*-b$", "$s_k^*$"]); bx.set_yticks([f(sk)], ["$p_k^*$"]); bx.tick_params(length=0)
bx.set_xlabel("Supply of $i$"); save(fig, 5, w_pad=1.6)

# ---------- Fig 6: cost of blocking against the rent share
w = .2; r = np.linspace(0, 1, 5001); fig, ax = plt.subplots(figsize=(5.6, 3.3))
for lam, c, ls in ((0, B, "-"), (.25, A, (0, (6, 2))), (.5, G, (0, (3, 1.5))), (1, V, (0, (1, 1)))):
    q = (1 - lam)*(1 - w); C = (1 - r)*(1 - q/(1 + r)); ax.plot(r, C, color=c, ls=ls, lw=2); ax.text(-.015, C[0], rf"$\lambda={lam:g}$", ha="right", va="center", fontsize=9)
    if q > .5: rs = np.sqrt(2*q) - 1; assert abs(r[C.argmax()] - rs) < 1e-3; dot(ax, rs, (np.sqrt(2) - np.sqrt(q))**2, c=c)
    else: assert C.argmax() == 0
ax.axhline(w, color=INK, lw=1); ax.text(1.0, w + .015, r"voting: $\omega=0.2$", ha="right", va="bottom", fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_yticks([0, .2, .4, .6, .8, 1]); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0); ax.grid(axis="y", color="#e1e0d9", lw=.6); ax.set_axisbelow(True)
for t in (0, .2, .4, .6, .8, 1): ax.text(1.015, t, f"{t:g}", va="center", fontsize=9, color=MUT)
ax.set_xlabel(r"Share of the gain paid as rent, $\rho$  (steep curve at 0, flat curve at 1)"); ax.set_title(r"Cost of blocking as a fraction of the gain, $C_0(\lambda)/G$", loc="left", fontsize=10); save(fig, 6)

# ---------- Fig 7: adjustment in the numerical example (best last trades, computed)
f = lambda s: s*s/1e9 + 50; F = lambda s: s**3/3e9 + 50*s; names = ["Diana", "Allen", "Cody", "Status quo", "Bernard"]
eq = np.array([1.2e6, 1.1e6, 1.05e6, 1e6, np.sqrt(8.5e11)]); Y = eq*f(eq) - F(eq); order = [3, 0, 1, 2, 4]; lot = 100.; val = lambda j, s: (F(s) + Y[j])/s
win = lambda z: max(order, key=lambda j: (z[j], -order.index(j)))
def wealth(x, j, to, h, sell=()):                                       # move market j to supply `to`; also sell h shares in the markets in `sell`
    z = x.copy(); z[j] = to
    for i in sell: z[i] = x[i] - h
    w = win(z); return (h + z[w] - x[w])*val(w, z[w]) - (F(z[w]) - F(x[w])), z
def best_buy(x):                                                        # most profitable last trade of an outsider: one market, supplies in lots
    c = [(0., x)]
    for j in range(5):
        lead = max(np.delete(x, j)); to = max(eq[j], lead + lot, x[j]); c.append(wealth(x, j, np.ceil(to/lot)*lot, 0.))
    return max(c, key=lambda z: z[0])
x0 = np.full(5, 1e6); g1, x1 = best_buy(x0); assert x1[0] == 1.2e6 and abs(g1 - 45.3333e6) < 1e4
g2, x2 = best_buy(x1); assert win(x2) == 1 and x2[1] == 1.2e6 + lot and abs(g2 - 1.222e6) < 3e4
h = 5e4; x3 = x2.copy(); x3[1] -= h; assert win(x3) == 0 and h*val(0, x3[0]) > h*val(1, x2[1])                          # a holder of 50,000 shares sells Allen
assert best_buy(x3)[0] == 0 and all(val(j, x3[j]) <= val(j, eq[0]) for j in range(1, 5))                               # Theorem 2(iii): stable
xb = np.maximum(eq, 1e6); assert best_buy(xb)[0] == 0 and win(xb) == 0
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True); col = [B, A, G, MUT, MUT]; sty = ["-", (0, (6, 2)), (0, (3, 1.5)), "-", "-"]
for ax, P, ti in zip(axs, ([x0, x1, x2, x3], [x0, xb, xb, xb]), ("(a) Only Diana is raised at first", "(b) All contenders are raised at first")):
    P = f(np.array(P)); panel(ax, ti)
    for j in ((3, 1, 0) if ax is axs[0] else (3, 2, 1, 0)): ax.step(np.append(np.arange(4), 3.6), np.append(P[:, j], P[-1, j]), where="post", color=col[j], ls=sty[j], lw=1.2 if j == 3 else 2, zorder=2 + (j == 0))
    for t in range(4): j = win(np.array([x0, x1, x2, x3][t] if ax is axs[0] else ([x0, xb, xb, xb][t]))); dot(ax, t + .0, P[t, j], c=col[j], s=8)
    ax.set_xticks(range(4), ["opening", "trade 1", "trade 2", "trade 3"]); ax.set_xlim(-.25, 4.55); ax.set_ylim(1000, 1540); ax.set_yticks([1050, 1152.5, 1260, 1490], ["1,050", "1,152.5", "1,260", "1,490"]); ax.grid(axis="y", color="#e1e0d9", lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    for j, t in ((0, "Diana"), (1, "Allen"), (2, "Cody" if ax is axs[1] else ""), (3, "others")): ax.text(3.66, P[-1, j], t, va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1.2))
axs[0].set_ylabel("Price ($)"); save(fig, 7, w_pad=1.2)
print(f"Figures 1 to 7 drawn. Fig. 7: gains of the first and second trader ${g1/1e6:.1f}m and ${g2/1e6:.1f}m; Allen after trade 3 at {x3[1]:.0f} shares, ${f(x3[1]):.0f}")
