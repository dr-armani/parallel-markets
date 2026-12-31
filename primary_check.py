"""Checks of the results on Parallel Primary Markets with productive capital (Section 8 and Appendices B and C).
Curve f(s) = alpha s^k + beta, fund F(s) = alpha s^(k+1)/(k+1) + beta s, equity value V(s) = (1+r) F(s) + Y."""
import random, math
f = lambda s, a, b, k: a*s**k + b
F = lambda s, a, b, k: a*s**(k+1)/(k+1) + b*s
v = lambda s, a, b, k, r, Y: ((1+r)*F(s, a, b, k) + Y)/s
Phi = lambda s, a, b, k: s*f(s, a, b, k) - F(s, a, b, k)

def supply(a, b, k, r, Y):
    """Equilibrium supply by bisection on v - f (positive below, negative above)."""
    lo, hi = 1e-12, 1.0
    while v(hi, a, b, k, r, Y) > f(hi, a, b, k): hi *= 2
    for _ in range(200):
        mid = (lo+hi)/2
        if v(mid, a, b, k, r, Y) > f(mid, a, b, k): lo = mid
        else: hi = mid
    return (lo+hi)/2
close = lambda x, y, t=1e-6: abs(x-y) <= t*max(1, abs(x), abs(y))
random.seed(11)
def draw():
    k = random.choice([0.5, 1, 1.5, 2, 3])
    return random.uniform(.05, 3), random.uniform(.05, 3), k

# Theorem 6(i)-(ii) and Appendix B: one sign change of v - f; closed forms; comparative statics
n = 5000
for t in range(n):
    a, b, k = draw(); eq = t % 2
    r = random.uniform(.05, .95)*k if eq else random.uniform(-.9, .95*k)
    Y = 0.0 if eq else random.uniform(.05, 30)
    s = supply(a, b, k, r, Y)
    for j in range(1, 60):
        x = s*(10**(-3 + 6*j/60))
        if abs(x/s-1) > 1e-3: assert (v(x, a, b, k, r, Y) > f(x, a, b, k)) == (x < s)
    if eq:
        assert close(s, ((k+1)*b*r/(a*(k-r)))**(1/k)); assert close(f(s, a, b, k), k*b*(1+r)/(k-r))
    elif k == 1:
        q = math.sqrt(b*b*r*r + 2*a*(1-r)*Y)
        assert close(s, (b*r+q)/(a*(1-r))); assert close(f(s, a, b, 1), (b+q)/(1-r))
    r2 = r + .01*(k-r)
    assert supply(a, b, k, r2, Y) > s and supply(a, b, k, r, Y+.1) > s
print(f"Theorem 6(i)-(ii), Appendix B: {n} random curves and projects, unique stable supply, closed forms and monotonicity hold")
# quadratic curve with Y > 0 (root in Appendix B and Section S5 of the supplement)
for _ in range(n):
    a, b = random.uniform(.05, 3), random.uniform(.05, 3); r, Y = random.uniform(.02, 1.9), random.uniform(.01, 30)
    s = supply(a, b, 2, r, Y); D = 4*(r*b)**3 - 9*a*(2-r)*Y*Y
    if D < 0:
        c = (3*Y/(2*a*(2-r)))**(1/3); q = math.sqrt(1 - 4*(r*b)**3/(9*a*Y*Y*(2-r)))
        s2 = c*((1+q)**(1/3) + math.copysign(abs(1-q)**(1/3), 1-q))
    else:
        p = r*b/(a*(2-r)); s2 = 2*math.sqrt(p)*math.cos(math.acos(min(1, 3*Y/(2*r*b)/math.sqrt(p)))/3)
    assert close(s, s2, 1e-5)
print(f"Quadratic curve: closed-form root matches in {n} cases")

# Theorem 6(iii): price ranks supply, fund, equity value, net value
for _ in range(n):
    a, b, k = draw(); P = []
    for i in range(4):
        r, Y = random.uniform(0, .9*k), random.uniform(.1, 30); s = supply(a, b, k, r, Y)
        nv = (1+r)*F(s, a, b, k) + Y - F(s, a, b, k)
        assert close(nv, Phi(s, a, b, k), 1e-5); P.append((f(s, a, b, k), s, F(s, a, b, k), s*v(s, a, b, k, r, Y), nv))
    top = max(P); assert all(top[c] == max(x[c] for x in P) for c in range(5))
print(f"Theorem 6(iii): price ranking coincides with the other four rankings in {n} draws of four alternatives")

# Appendix C: solvency with path-dependent random trading in M markets
for _ in range(300):
    a, b, k = draw(); M, H = random.randint(2, 4), random.randint(2, 5); s0 = 10.0
    hold = {(h, i): s0/H for h in range(H) for i in range(M)}; net = {(h, i): 0.0 for h in range(H) for i in range(M)}
    cash = [random.uniform(0, 60) for _ in range(H)]; s = [s0]*M
    for _ in range(80):
        h, i = random.randrange(H), random.randrange(M); d = random.uniform(-hold[h, i], 3)
        cost = F(s[i]+d, a, b, k) - F(s[i], a, b, k)
        if max(net[h, i]+cost, max(net[h, j] for j in range(M) if j != i)) <= cash[h]:
            s[i] += d; hold[h, i] += d; net[h, i] += cost
    for w in range(M):
        assert all(cash[h]-net[h, w] >= -1e-9 for h in range(H))
        assert close(F(s0, a, b, k) + sum(net[h, w] for h in range(H)), F(s[w], a, b, k))
        assert close(sum(hold[h, w] for h in range(H)), s[w])
print("Appendix C: 300 random trading rounds, solvent in every selection state")

# Lemma 3 and Remark 1: best target supply of a trader when others hold y shares
for _ in range(n):
    a, b, k = draw(); Y = random.uniform(.1, 30); s = supply(a, b, k, 0, Y); y = random.uniform(.02, 1.6)*s
    W = lambda x: (x-y)*v(x, a, b, k, 0, Y) - F(x, a, b, k)
    tgt = max(s, y); assert all(W(y+(5*s)*j/400) <= W(tgt)+1e-8*max(1, abs(W(tgt))) for j in range(401))
    r = random.uniform(.05, .8)*k; x = random.uniform(1.05, 3)*y; w = (x-y)/x
    W2 = lambda x: (x-y)*v(x, a, b, k, r, Y) - F(x, a, b, k); e = 1e-5*x
    d = (W2(x+e)-W2(x-e))/(2*e); fx = f(x, a, b, k)
    assert close(d, (1-w)*(v(x, a, b, k, r, Y)-fx) + w*r*fx, 1e-4)
print(f"Lemma 3 and Remark 1: {n} draws, equilibrium supply is the best target when r=0; marginal condition holds when r>0")

# Appendix B: curve updates
for _ in range(n):
    a, b, k = draw(); r, Y = random.uniform(0, .9*k), random.uniform(.1, 30); s = supply(a, b, k, r, Y); F1 = F(s, a, b, k)
    g = random.uniform(-.1, .5); dF = g*F1; F2 = F1+dF
    a1, b1 = a-(k+1)*dF/(k*s**(k+1)), b+(k+1)*dF/(k*s)
    assert close(f(s, a1, b1, k), f(s, a, b, k)) and close(F(s, a1, b1, k), F2)
    a2, b2 = (k+1)*(r*F2+Y)/(k*s**(k+1)), ((k-r)*F2-Y)/(k*s)
    assert close(F(s, a2, b2, k), F2) and close(f(s, a2, b2, k), v(s, a, b, k, r, Y)+(1+r)*dF/s, 1e-5)
    if b2 > 0 and a2 > 0: assert close(supply(a2, b2, k, r, Y), s, 1e-5)
    assert g < 0 or (a2 > 0 and b2 > 0)
    if k == 1:
        eta = 2*g*Y/(a*s*s); assert close(a2, (1+g-eta)*a, 1e-5) and close(b2, (1+g)*b+eta*a*s/2, 1e-5)
print(f"Appendix B: both updates verified in {n} draws")

# Theorem 4: capture on the curve, passive holders (r_j = 0 is the case in the paper)
for _ in range(n):
    a, b, k = draw(); rj, rw = random.uniform(0, .5*k), random.uniform(0, .8*k); Yj, Yw = random.uniform(.1, 20), random.uniform(.1, 40)
    sj, sw = supply(a, b, k, rj, Yj), supply(a, b, k, rw, Yw)
    if sw <= sj*1.001: continue
    z = random.uniform(0, .9)*sj; y = sj-z; dF = F(sw, a, b, k)-F(sj, a, b, k); pj = f(sj, a, b, k); X = dF-pj*(sw-sj)
    vj = v(sw, a, b, k, rj, Yj); loss = z*pj - ((z+sw-sj)*vj - dF)
    assert close(loss, y/sw*X - (1-y/sw)*rj*dF, 1e-5)
    if k == 1:
        s1, s2 = supply(a, b, 1, 0, Yj), supply(a, b, 1, 0, Yw)
        if s2 > s1:
            d = F(s2, a, b, 1)-F(s1, a, b, 1); L = d-(s2-s1)*v(s2, a, b, 1, 0, Yj)
            assert close(L, math.sqrt(Yj/Yw)*(math.sqrt(Yw)-math.sqrt(Yj))**2, 1e-5)
print(f"Theorem 4: loss formula verified in up to {n} draws")
# counter-selling (r_j = 0): others sell q in small lots while A restores supply s_w after each sale
a, b, k, Yj, Yw = 1, 2, 1, 8, 32; sj, sw = 4.0, 8.0; pj, pw = 6.0, 10.0
for q in (0, 2, 4):
    m = 20000; e = q/m; outlay = F(sw, a, b, k)-F(sj, a, b, k) + m*(F(sw, a, b, k)-F(sw-e, a, b, k))
    L = outlay - (sw-sj+q)*v(sw, a, b, k, 0, Yj); vj = v(sw, a, b, k, 0, Yj)
    assert close(L, (sj-q)*(vj-pj)+q*(pw-pj), 1e-3); print(f"  others sell {q}: loss {L:.3f}")
print("Equilibrium supplies for f(s) = s + 2:", [(Y, round(supply(1, 2, 1, 0, Y), 3)) for Y in (8, 18, 32)], [(round(r, 3), round(supply(1, 2, 1, r, 0), 3)) for r in (.2, 1/3, .5)])
# Quadratic curve of Section 9, after a redemption to 1,100,000 shares and a retained profit of $40m
a, b = 1e-9, 50; so = 1.1e6; F1 = F(so, a, b, 2); dF = 40e6
print("Quadratic curve:", f(1e6, a, b, 2), F(1e6, a, b, 2)/1e6, f(1.2e6, a, b, 2), F(1.2e6, a, b, 2)/1e6, f(so, a, b, 2), F1/1e6,
      a-1.5*dF/so**3, b+1.5*dF/so, (F1+dF)/F1, (F1+dF)/F1*f(so, a, b, 2), "Y for Diana (r=0), $m:", Phi(1.2e6, a, b, 2)/1e6)
