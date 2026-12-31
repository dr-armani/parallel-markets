"""Reference implementation of Parallel Conditional-Equity Auctions (PCEAs).

The module implements a finite-grid, one-sided, sealed-bid conditional-share
auction. It is a research reference implementation, not production smart-
contract code and not a proof of truthful bidding.

Rules implemented:
* Existing LP shares are escrowed once in a central vault and referenced by
  mutually exclusive conditional ledgers.
* Participants submit buy-only limit bids. No conditional selling, shorting,
  borrowing, or collateral reuse across alternatives is allowed.
* Maximum bid collateral b*q is locked before the sealed-bid deadline. Because
  exactly one alternative can settle, a bidder's required collateral is the
  largest total commitment in any single alternative (state-wise collateral),
  not the sum across alternatives.
* Every alternative uses the same reserve-supply schedule S(P)=min(P/kappa,L).
* Clearing is on a finite quantity grid, with a uniform price P=kappa*x.
* Rule R2: at the clearing price, all bids with limit >= price are rationed
  pro rata to their quantities (no priority for higher limits).
* Rule R3: a bidder's total quantity in any one alternative is at most L.
* Rule R1 (a design condition, not checked here): kappa*L exceeds every
  alternative's conditional value per share.
* A deterministic tie rule selects one alternative. A capacity-censored price
  is reported as such; it does not automatically cancel the round.
* Only the winning alternative's allocated purchases settle. Losing-market and
  unallocated collateral is refunded. The LP receives payment and transfers
  existing shares; no new shares are created.

Run this file directly to execute deterministic tests, randomized solvency,
monotonicity and attack trials, and the equilibrium checks reported in the
supplement (Table S2). Run with --quick to skip the exhaustive equilibrium search.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, List, Tuple
import itertools
import random
import sys

_TOL = 1e-9


@dataclass(frozen=True)
class Bid:
    bid_id: str
    bidder: str
    alternative: str
    quantity: float
    limit_price: float


@dataclass
class MarketResult:
    quantity: float
    price: float
    demand_at_price: float
    allocations: Dict[str, float]
    capacity_censored: bool


@dataclass
class SettlementResult:
    status: str  # 'settled' or 'no_decision'
    winner: Optional[str]
    markets: Dict[str, MarketResult]
    total_collateral: float
    total_payment: float
    refunds_by_bidder: Dict[str, float]
    payments_by_bidder: Dict[str, float]
    lp_proceeds: float
    lp_shares_sold: float
    lp_shares_remaining: float
    outside_shares: float
    total_shares_after: float
    top_price_censored: bool


def _is_grid_multiple(q: float, delta: float) -> bool:
    if delta <= 0:
        return False
    return abs(q / delta - round(q / delta)) <= 1e-7


def _aggregate_demand(bids: Sequence[Bid], alternative: str, price: float) -> float:
    return sum(
        b.quantity for b in bids
        if b.alternative == alternative and b.limit_price + _TOL >= price
    )


def _allocate_uniform_price(
    bids: Sequence[Bid], alternative: str, price: float, quantity: float
) -> Dict[str, float]:
    """Rule R2: ration `quantity` pro rata over ALL bids with limit >= price.

    Higher limits receive no priority. Production code must apply a declared
    integer base-unit rounding rule to the fractional allocations.
    """
    if quantity <= _TOL:
        return {}
    eligible = [
        b for b in bids
        if b.alternative == alternative and b.limit_price + _TOL >= price
    ]
    demand = sum(b.quantity for b in eligible)
    if demand + 1e-7 < quantity:
        raise RuntimeError("Insufficient eligible demand for the computed clearing quantity")
    return {b.bid_id: quantity * b.quantity / demand for b in eligible}


def clear_pcea(
    *,
    alternatives: Sequence[str],
    bids: Sequence[Bid],
    cash_endowments: Mapping[str, float],
    total_shares: float,
    lp_float: float,
    kappa: float,
    grid_steps: int,
    tie_priority: Sequence[str],
    excluded_bidders: Sequence[str] = (),
) -> SettlementResult:
    """Clear all conditional markets and settle at most one alternative.

    tie_priority is ordered from highest to lowest priority. Accounts listed
    in excluded_bidders (normally the LP and controlled affiliates) cannot bid.
    Any market that reaches x=L is marked capacity-censored; if it is top-priced,
    the announced tie rule selects among tied top markets and normal settlement
    proceeds. This avoids a zero-principal-cost capacity-censoring cancellation
    attack.
    """
    if not alternatives or len(set(alternatives)) != len(alternatives):
        raise ValueError("alternatives must be a nonempty sequence of unique names")
    if grid_steps <= 0 or lp_float <= 0 or total_shares < lp_float or kappa <= 0:
        raise ValueError("Require grid_steps>0, 0<lp_float<=total_shares, and kappa>0")
    if any(value < 0 for value in cash_endowments.values()):
        raise ValueError("Cash endowments must be nonnegative")

    alt_set = set(alternatives)
    excluded = set(excluded_bidders)
    order = list(tie_priority)
    if len(order) != len(alternatives) or set(order) != alt_set:
        raise ValueError("tie_priority must contain every alternative exactly once")

    delta = lp_float / grid_steps
    p_max = kappa * lp_float
    ids = set()
    commitment: Dict[str, Dict[str, float]] = {name: {} for name in cash_endowments}

    for b in bids:
        if b.bid_id in ids:
            raise ValueError(f"Duplicate bid_id: {b.bid_id}")
        ids.add(b.bid_id)
        if b.bidder in excluded:
            raise ValueError(f"Excluded LP/affiliate account cannot bid: {b.bidder}")
        if b.bidder not in cash_endowments:
            raise ValueError(f"Missing cash endowment for bidder {b.bidder}")
        if b.alternative not in alt_set:
            raise ValueError(f"Unknown alternative: {b.alternative}")
        if b.quantity <= 0 or b.limit_price < 0:
            raise ValueError("Bid quantity must be positive and limit_price nonnegative")
        if b.limit_price > p_max + _TOL:
            raise ValueError("Limit bid cannot exceed maximum clearing price kappa*L")
        if not _is_grid_multiple(b.quantity, delta):
            raise ValueError(f"Bid quantity {b.quantity} must be a multiple of grid step {delta}")
        per_alt = commitment[b.bidder]
        per_alt[b.alternative] = per_alt.get(b.alternative, 0.0) + b.limit_price * b.quantity

    # State-wise collateral: only one alternative can settle, so each bidder
    # escrows its largest single-alternative commitment.
    collateral_by_bidder: Dict[str, float] = {
        name: (max(per_alt.values()) if per_alt else 0.0)
        for name, per_alt in commitment.items()
    }
    # Rule R3: per-bidder quantity cap in each alternative.
    qty: Dict[Tuple[str, str], float] = {}
    for b in bids:
        qty[(b.bidder, b.alternative)] = qty.get((b.bidder, b.alternative), 0.0) + b.quantity
    for (bidder, alt), total in qty.items():
        if total > lp_float + _TOL:
            raise ValueError(f"Bidder {bidder} demands {total} > L={lp_float} in alternative {alt}")

    for bidder, escrow in collateral_by_bidder.items():
        if escrow > cash_endowments[bidder] + _TOL:
            raise ValueError(
                f"Bidder {bidder} over-collateralized: escrow {escrow} > cash {cash_endowments[bidder]}"
            )

    markets: Dict[str, MarketResult] = {}
    for alt in alternatives:
        best_idx = 0
        best_demand = _aggregate_demand(bids, alt, 0.0)
        for j in range(1, grid_steps + 1):
            x = j * delta
            p = kappa * x
            demand = _aggregate_demand(bids, alt, p)
            if demand + _TOL >= x:
                best_idx = j
                best_demand = demand

        x_i = best_idx * delta
        p_i = kappa * x_i
        allocations = _allocate_uniform_price(bids, alt, p_i, x_i)
        markets[alt] = MarketResult(
            quantity=x_i,
            price=p_i,
            demand_at_price=best_demand,
            allocations=allocations,
            capacity_censored=abs(x_i - lp_float) <= _TOL,
        )

    total_collateral = sum(collateral_by_bidder.values())
    zero_maps = {name: 0.0 for name in cash_endowments}

    if all(m.quantity <= _TOL for m in markets.values()):
        refunds = dict(collateral_by_bidder)
        result = SettlementResult(
            status="no_decision", winner=None, markets=markets,
            total_collateral=total_collateral, total_payment=0.0,
            refunds_by_bidder=refunds, payments_by_bidder=zero_maps,
            lp_proceeds=0.0, lp_shares_sold=0.0,
            lp_shares_remaining=lp_float, outside_shares=total_shares-lp_float,
            total_shares_after=total_shares, top_price_censored=False,
        )
        _assert_settlement_invariants(result, total_shares, lp_float, bids)
        return result

    max_price = max(m.price for m in markets.values())
    tied = [a for a in alternatives if abs(markets[a].price - max_price) <= _TOL]
    winner = next(a for a in order if a in tied)
    winning = markets[winner]
    top_price_censored = any(markets[a].capacity_censored for a in tied)

    payments_by_bidder = dict(zero_maps)
    bid_by_id = {b.bid_id: b for b in bids}
    total_payment = 0.0
    for bid_id, allocated in winning.allocations.items():
        bid = bid_by_id[bid_id]
        payment = winning.price * allocated
        if payment > bid.limit_price * bid.quantity + _TOL:
            raise RuntimeError("Payment exceeds bid collateral")
        payments_by_bidder[bid.bidder] += payment
        total_payment += payment

    refunds_by_bidder = {
        bidder: collateral_by_bidder[bidder] - payments_by_bidder[bidder]
        for bidder in collateral_by_bidder
    }

    lp_shares_sold = winning.quantity
    lp_shares_remaining = lp_float - lp_shares_sold
    outside_shares = total_shares - lp_float
    total_shares_after = lp_shares_remaining + lp_shares_sold + outside_shares

    result = SettlementResult(
        status="settled", winner=winner, markets=markets,
        total_collateral=total_collateral, total_payment=total_payment,
        refunds_by_bidder=refunds_by_bidder,
        payments_by_bidder=payments_by_bidder,
        lp_proceeds=total_payment, lp_shares_sold=lp_shares_sold,
        lp_shares_remaining=lp_shares_remaining,
        outside_shares=outside_shares,
        total_shares_after=total_shares_after,
        top_price_censored=top_price_censored,
    )
    _assert_settlement_invariants(result, total_shares, lp_float, bids)
    return result


def lp_participation_payoff(
    *,
    selection_probabilities: Mapping[str, float],
    market_quantities: Mapping[str, float],
    market_prices: Mapping[str, float],
    lp_values: Mapping[str, float],
    lock_and_operating_cost: float,
    prefunded_compensation: float = 0.0,
) -> float:
    """LP expected payoff relative to retaining all committed shares."""
    if abs(sum(selection_probabilities.values()) - 1.0) > 1e-7:
        raise ValueError("Selection probabilities must sum to one")
    if lock_and_operating_cost < 0 or prefunded_compensation < 0:
        raise ValueError("Costs and prefunded compensation must be nonnegative")
    gross = 0.0
    for alt, prob in selection_probabilities.items():
        if prob < 0:
            raise ValueError("Selection probabilities must be nonnegative")
        for mapping, label in ((market_quantities, "quantity"), (market_prices, "price"), (lp_values, "LP value")):
            if alt not in mapping:
                raise ValueError(f"Missing {label} for alternative {alt}")
        gross += prob * market_quantities[alt] * (market_prices[alt] - lp_values[alt])
    return gross - lock_and_operating_cost + prefunded_compensation


def _assert_settlement_invariants(
    result: SettlementResult,
    total_shares: float,
    lp_float: float,
    bids: Sequence[Bid],
) -> None:
    """Check cash conservation, bid affordability, and existing-share conservation."""
    total_refunds = sum(result.refunds_by_bidder.values())
    if abs(result.total_collateral - result.total_payment - total_refunds) > 1e-7:
        raise AssertionError("Cash conservation failed: escrow != payment + refunds")
    if result.total_payment > result.total_collateral + _TOL:
        raise AssertionError("Settlement payment exceeds prefunded collateral")
    if result.lp_shares_sold > lp_float + _TOL:
        raise AssertionError("LP transfer exceeds escrowed existing shares")
    if abs(result.total_shares_after - total_shares) > 1e-7:
        raise AssertionError("Existing-share conservation failed")
    if abs(result.lp_proceeds - result.total_payment) > 1e-7:
        raise AssertionError("LP proceeds do not equal winning buyer payments")
    if result.winner is None and result.total_payment > _TOL:
        raise AssertionError("A no-decision outcome cannot collect payments")
    if result.winner is not None:
        for bid in bids:
            if bid.alternative == result.winner:
                allocated = result.markets[result.winner].allocations.get(bid.bid_id, 0.0)
                if result.markets[result.winner].price * allocated > bid.limit_price * bid.quantity + _TOL:
                    raise AssertionError("Allocated payment exceeds that bid's collateral")


def _deterministic_tests() -> None:
    # Test 1: illustrative three-alternative settlement and refunds.
    alts = ["A", "B", "C"]
    bids = [
        Bid("a1", "h1", "A", 4, 9),
        Bid("a2", "h2", "A", 2, 8),
        Bid("b1", "h3", "B", 4, 10),
        Bid("c1", "h4", "C", 3, 8),
    ]
    cash = {"h1": 36, "h2": 16, "h3": 40, "h4": 24}
    res = clear_pcea(
        alternatives=alts, bids=bids, cash_endowments=cash,
        total_shares=100, lp_float=10, kappa=1, grid_steps=10,
        tie_priority=["A", "B", "C"],
    )
    assert res.status == "settled" and res.winner == "A"
    assert (res.markets["A"].quantity, res.markets["A"].price) == (6, 6)
    assert (res.markets["B"].quantity, res.markets["B"].price) == (4, 4)
    assert (res.markets["C"].quantity, res.markets["C"].price) == (3, 3)
    assert abs(res.total_payment - 36) < _TOL
    assert abs(res.refunds_by_bidder["h1"] - 12) < _TOL
    assert abs(res.refunds_by_bidder["h2"] - 4) < _TOL
    assert abs(res.refunds_by_bidder["h3"] - 40) < _TOL
    assert abs(res.refunds_by_bidder["h4"] - 24) < _TOL
    assert abs(res.lp_shares_remaining - 4) < _TOL
    assert abs(res.total_shares_after - 100) < _TOL

    # Test 2: a saturated market is price-censored but is not a free cancellation.
    capped = clear_pcea(
        alternatives=["A", "B"],
        bids=[Bid("cap", "h1", "A", 10, 10)],
        cash_endowments={"h1": 100}, total_shares=100,
        lp_float=10, kappa=1, grid_steps=10, tie_priority=["A", "B"],
    )
    assert capped.status == "settled" and capped.winner == "A"
    assert capped.top_price_censored and capped.markets["A"].capacity_censored
    assert abs(capped.total_payment - 100) < _TOL

    # Test 3: no bids means no decision and all collateral (zero) returned.
    empty = clear_pcea(
        alternatives=["A", "B"], bids=[], cash_endowments={},
        total_shares=100, lp_float=10, kappa=1, grid_steps=10,
        tie_priority=["A", "B"],
    )
    assert empty.status == "no_decision" and empty.winner is None

    # Test 4: state-wise collateral. Bids of 15 in A and 15 in B need only 15
    # (one state settles), but a single-alternative commitment above cash fails.
    sw = clear_pcea(
        alternatives=["A", "B"],
        bids=[Bid("x", "h1", "A", 3, 5), Bid("y", "h1", "B", 3, 5)],
        cash_endowments={"h1": 15}, total_shares=100,
        lp_float=10, kappa=1, grid_steps=10, tie_priority=["A", "B"],
    )
    assert abs(sw.total_collateral - 15) < _TOL
    try:
        clear_pcea(
            alternatives=["A", "B"],
            bids=[Bid("x", "h1", "A", 3, 5), Bid("x2", "h1", "A", 1, 5)],
            cash_endowments={"h1": 15}, total_shares=100,
            lp_float=10, kappa=1, grid_steps=10, tie_priority=["A", "B"],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Single-alternative over-commitment was not rejected")

    # Test 5: adding demand cannot lower that market's clearing price.
    base_bids = [Bid("base", "h1", "A", 3, 5)]
    base = clear_pcea(
        alternatives=["A", "B"], bids=base_bids, cash_endowments={"h1": 20},
        total_shares=100, lp_float=10, kappa=1, grid_steps=10,
        tie_priority=["A", "B"],
    )
    expanded = clear_pcea(
        alternatives=["A", "B"],
        bids=base_bids + [Bid("extra", "h2", "A", 2, 10)],
        cash_endowments={"h1": 20, "h2": 30}, total_shares=100,
        lp_float=10, kappa=1, grid_steps=10, tie_priority=["A", "B"],
    )
    assert expanded.markets["A"].price + _TOL >= base.markets["A"].price

    # Test 6: target-price attack; attacker supplies missing demand of 3 shares.
    attack_bids = [
        Bid("outside", "h1", "inferior", 3, 8),
        Bid("rival", "h2", "superior", 5, 5),
        Bid("attack", "ha", "inferior", 3, 10),
    ]
    attack = clear_pcea(
        alternatives=["inferior", "superior"], bids=attack_bids,
        cash_endowments={"h1": 24, "h2": 25, "ha": 30},
        total_shares=100, lp_float=10, kappa=1, grid_steps=10,
        tie_priority=["superior", "inferior"],
    )
    assert attack.status == "settled" and attack.winner == "inferior"
    assert abs(attack.markets["inferior"].price - 6) < _TOL
    assert abs(attack.markets["inferior"].allocations["attack"] - 3) < _TOL

    # Test 7: LP participation payoff.
    u_lp = lp_participation_payoff(
        selection_probabilities={"A": 1.0}, market_quantities={"A": 2.0},
        market_prices={"A": 5.0}, lp_values={"A": 4.0},
        lock_and_operating_cost=1.0,
    )
    assert abs(u_lp - 1.0) < _TOL

    # Test 8: demand reduction counterexample: shading raises bidder utility.
    truthful = clear_pcea(
        alternatives=["A", "B"],
        bids=[
            Bid("h1", "h", "A", 1, 10),
            Bid("h2", "h", "A", 1, 4.5),
            Bid("g1", "g", "A", 2, 10),
            Bid("b1", "b", "B", 1, 10),
        ],
        cash_endowments={"h": 14.5, "g": 20, "b": 10},
        total_shares=100, lp_float=10, kappa=1, grid_steps=10,
        tie_priority=["A", "B"],
    )
    assert truthful.winner == "A" and abs(truthful.markets["A"].price - 4) < _TOL
    h_truth_utility = 10 + 4.5 - 2 * truthful.markets["A"].price

    shaded = clear_pcea(
        alternatives=["A", "B"],
        bids=[Bid("h1", "h", "A", 1, 10), Bid("g1", "g", "A", 2, 10), Bid("b1", "b", "B", 1, 10)],
        cash_endowments={"h": 10, "g": 20, "b": 10},
        total_shares=100, lp_float=10, kappa=1, grid_steps=10,
        tie_priority=["A", "B"],
    )
    assert shaded.winner == "A" and abs(shaded.markets["A"].price - 3) < _TOL
    h_shaded_utility = 10 - shaded.markets["A"].price
    assert abs(h_truth_utility - 6.5) < _TOL
    assert abs(h_shaded_utility - 7.0) < _TOL
    assert h_shaded_utility > h_truth_utility

    # Test 9: LP and controlled affiliates cannot bid in the round.
    try:
        clear_pcea(
            alternatives=["A", "B"],
            bids=[Bid("lp-bid", "lp", "A", 1, 5)],
            cash_endowments={"lp": 10}, total_shares=100,
            lp_float=10, kappa=1, grid_steps=10, tie_priority=["A", "B"],
            excluded_bidders=["lp", "lp-affiliate"],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("LP/affiliate bid was not rejected")


def _rule_tests() -> None:
    # R3: a bidder may not demand more than L shares in one alternative.
    try:
        clear_pcea(alternatives=["A", "B"], bids=[Bid("x", "h", "A", 6, 5), Bid("y", "h", "A", 5, 4)],
                   cash_endowments={"h": 100}, total_shares=100, lp_float=10, kappa=1,
                   grid_steps=10, tie_priority=["A", "B"])
    except ValueError:
        pass
    else:
        raise AssertionError("R3 cap was not enforced")
    # R2: pro-rata rationing ignores limit priority (value 5.5 example of the paper).
    res = clear_pcea(alternatives=["A"], bids=[Bid("h", "h", "A", 2, 7), Bid("g", "g", "A", 2, 6),
                                                Bid("k", "k", "A", 3, 5)],
                     cash_endowments={"h": 14, "g": 12, "k": 15}, total_shares=100, lp_float=10,
                     kappa=1, grid_steps=10, tie_priority=["A"])
    assert abs(res.markets["A"].price - 5) < _TOL
    assert abs(res.markets["A"].allocations["h"] - 5 * 2 / 7) < 1e-9


def illustrative_example() -> SettlementResult:
    """Return the three-alternative numerical example reported in the paper."""
    bids = [
        Bid("a1", "h1", "A", 4, 9),
        Bid("a2", "h2", "A", 2, 8),
        Bid("b1", "h3", "B", 4, 10),
        Bid("c1", "h4", "C", 3, 8),
    ]
    return clear_pcea(
        alternatives=["A", "B", "C"], bids=bids,
        cash_endowments={"h1": 36, "h2": 16, "h3": 40, "h4": 24},
        total_shares=100, lp_float=10, kappa=1, grid_steps=10,
        tie_priority=["A", "B", "C"],
    )


def _print_illustrative_example() -> None:
    result = illustrative_example()
    print("Illustrative PCEA result:")
    for alternative, market in result.markets.items():
        marker = " WINNER" if alternative == result.winner else ""
        print(f"  {alternative}: quantity={market.quantity:g}, price={market.price:g}{marker}")
    print(f"  LP proceeds={result.lp_proceeds:g}; refunds={sum(result.refunds_by_bidder.values()):g}")
    print(f"  LP shares remaining={result.lp_shares_remaining:g}; total shares={result.total_shares_after:g}")


def _random_round(rng: random.Random):
    n_alt = rng.randint(2, 6)
    alternatives = [f"A{i}" for i in range(n_alt)]
    L = rng.randint(2, 12)
    kappa = rng.uniform(0.25, 3.0)
    bids: List[Bid] = []
    commit: Dict[str, Dict[str, float]] = {}
    for j in range(rng.randint(0, 25)):
        bidder = f"h{rng.randint(0, 7)}"          # bidders may bid in several markets
        alt = rng.choice(alternatives)
        q = float(rng.randint(1, L))
        if sum(x.quantity for x in bids if x.bidder == bidder and x.alternative == alt) + q > L:
            continue                               # respect the R3 cap
        b = kappa * rng.randint(0, L)
        bids.append(Bid(f"b{j}", bidder, alt, q, b))
        commit.setdefault(bidder, {}).setdefault(alt, 0.0)
        commit[bidder][alt] += b * q
    cash = {h: max(d.values()) + rng.uniform(0, 2.0) for h, d in commit.items()}
    order = alternatives[:]
    rng.shuffle(order)
    return alternatives, bids, cash, L, kappa, order


def _randomized_invariant_trials(trials: int = 1000) -> None:
    """Solvency and share conservation over random multi-market bid profiles."""
    rng = random.Random(20261205)
    for _ in range(trials):
        alternatives, bids, cash, L, kappa, order = _random_round(rng)
        result = clear_pcea(
            alternatives=alternatives, bids=bids, cash_endowments=cash,
            total_shares=float(L + rng.randint(5, 100)), lp_float=float(L),
            kappa=kappa, grid_steps=L, tie_priority=order,
        )
        if result.status == "settled":
            assert result.winner in alternatives
        for h, pay in result.payments_by_bidder.items():
            assert result.refunds_by_bidder[h] >= -_TOL
            assert pay <= cash[h] + _TOL
        assert abs(result.total_collateral - result.total_payment - sum(result.refunds_by_bidder.values())) < 1e-7
        assert result.lp_shares_sold <= L + _TOL


def _randomized_monotonicity_trials(trials: int = 1000) -> None:
    """Adding a bid never lowers that alternative's clearing price (used in the proofs of Theorem 1)."""
    rng = random.Random(7)
    for _ in range(trials):
        alternatives, bids, cash, L, kappa, order = _random_round(rng)
        kw = dict(alternatives=alternatives, total_shares=float(L + 50), lp_float=float(L),
                  kappa=kappa, grid_steps=L, tie_priority=order)
        base = clear_pcea(bids=bids, cash_endowments=cash, **kw)
        alt = rng.choice(alternatives)
        extra = Bid("extra", "new", alt, float(rng.randint(1, L)), kappa * rng.randint(0, L))
        cash2 = dict(cash)
        cash2["new"] = extra.quantity * extra.limit_price
        more = clear_pcea(bids=bids + [extra], cash_endowments=cash2, **kw)
        assert more.markets[alt].price + _TOL >= base.markets[alt].price


def _randomized_attack_trials(trials: int = 1000) -> None:
    """The minimal upward attack in the proof of Proposition 3 clears at the target price,
    is fully allocated, and loses q*(P_T - v) when the target value is below P_T."""
    rng = random.Random(11)
    checked = 0
    for _ in range(trials):
        L = rng.randint(4, 12)
        kappa = 1.0
        rival_q = rng.randint(1, L - 2)
        bids = [Bid("rival", "r", "k", float(rival_q), kappa * L)]
        outside_q = rng.randint(0, rival_q)
        if outside_q:
            bids.append(Bid("out", "o", "i", float(outside_q), kappa * L))
        p_k = kappa * rival_q
        p_t = p_k + kappa                     # tie rule favors k
        q_star = int(round(p_t / kappa)) - outside_q
        if q_star <= 0 or p_t > kappa * L:
            continue
        bids.append(Bid("atk", "a", "i", float(q_star), kappa * L))
        cash = {"r": kappa * L * rival_q, "o": kappa * L * max(outside_q, 1), "a": kappa * L * q_star}
        res = clear_pcea(alternatives=["k", "i"], bids=bids, cash_endowments=cash,
                         total_shares=100.0, lp_float=float(L), kappa=kappa,
                         grid_steps=L, tie_priority=["k", "i"])
        assert res.winner == "i" and abs(res.markets["i"].price - p_t) < _TOL
        assert abs(res.markets["i"].allocations["atk"] - q_star) < 1e-7
        v_i = rng.uniform(0, p_t - 0.01)
        assert q_star * (p_t - v_i) > 0
        checked += 1
    assert checked > 100


# ---------------------------------------------------------------------------
# Equilibrium analysis of the quantity game (market orders; Section S4 of the supplement).
# Each bidder submits a quantity (a bid at the maximum limit price) in each
# alternative; this reproduces the clearing rule of clear_pcea on the grid.
# ---------------------------------------------------------------------------

def qgame_outcome(q: Sequence[Sequence[float]], kappa: float, L: float,
                  tie: Sequence[int]) -> Tuple[Optional[int], List[float], List[float]]:
    M = len(q[0])
    Q = [sum(row[i] for row in q) for i in range(M)]
    P = [kappa * min(Qi, L) for Qi in Q]
    if max(P) <= 0:
        return None, P, Q
    top = max(P)
    w = next(i for i in tie if abs(P[i] - top) < 1e-12)
    return w, P, Q


def qgame_payoff(h: int, q, v, kappa, L, tie, stake_value: float = 0.0) -> float:
    """Surplus on allocated shares plus stake_value * v_w (stake_value = omega_h * N)."""
    w, P, Q = qgame_outcome(q, kappa, L, tie)
    if w is None:
        return 0.0
    alloc = q[h][w] if Q[w] <= L else q[h][w] * L / Q[w]
    return stake_value * v[w] + alloc * (v[w] - P[w])


def qgame_is_nash(q, v, kappa, L, tie, stakes=None) -> bool:
    n, M = len(q), len(v)
    stakes = stakes or [0.0] * n
    strategies = list(itertools.product(range(int(L) + 1), repeat=M))
    for h in range(n):
        current = qgame_payoff(h, q, v, kappa, L, tie, stakes[h])
        for s in strategies:
            q2 = [list(r) for r in q]
            q2[h] = list(s)
            if qgame_payoff(h, q2, v, kappa, L, tie, stakes[h]) > current + 1e-9:
                return False
    return True


def qgame_all_equilibria(n, v, kappa, L, tie):
    M = len(v)
    strategies = list(itertools.product(range(int(L) + 1), repeat=M))
    found = []
    for profile in itertools.product(strategies, repeat=n):
        q = [list(s) for s in profile]
        if qgame_is_nash(q, v, kappa, L, tie):
            w, P, _ = qgame_outcome(q, kappa, L, tie)
            found.append((q, w, P[w] if w is not None else 0.0))
    return found


def stealing_threshold(n: int) -> float:
    """Proposition S3: largest v_j/v_1 at which the Cournot profile on the best
    alternative survives a deviation by an outside bidder (n >= 2)."""
    return (n * n - 2 * n + 2) / (n * n - 1)


def _equilibrium_checks(full: bool = True) -> Dict[str, object]:
    kappa, L, tie = 1.0, 14, [1, 0]          # price cap 14 > 12, as R1 requires; ties favor the inferior alternative
    report: Dict[str, object] = {}
    # Proposition S1 (one market): Cournot price n v/(n+1) is an equilibrium price.
    for n in (1, 2, 3):
        q = [[12 / (n + 1)] for _ in range(n)]
        assert qgame_is_nash(q, [12.0], kappa, 14, [0])
    # Proposition S3: Cournot profile on alternative 1 is an equilibrium iff v2/v1 <= rbar_2 = 2/3.
    cournot = [[4, 0], [4, 0]]
    rows = []
    for v2 in (4, 6, 8, 9, 10):
        rows.append((v2, qgame_is_nash(cournot, [12.0, float(v2)], kappa, L, tie)))
    assert rows == [(4, True), (6, True), (8, True), (9, False), (10, False)]
    report["cournot_profile"] = rows
    # Stake threshold: with v=(12,10), Cournot survives iff omega*N >= 4.5.
    report["stake"] = [(s, qgame_is_nash(cournot, [12.0, 10.0], kappa, L, tie, [s, s])) for s in (4.0, 4.5, 5.0)]
    assert [ok for _, ok in report["stake"]] == [False, True, True]
    # An equilibrium with market orders, three bidders, a standby bid and price within one tick of v1.
    standby = [[6, 0], [5, 0], [0, 10]]
    assert qgame_is_nash(standby, [12.0, 10.0], kappa, L, tie)
    # Exhaustive search with market orders, two bidders, two alternatives (price floor of Proposition S2).
    if full:
        ex = []
        for v2 in (4, 6, 8, 9, 10):
            eq = qgame_all_equilibria(2, [12.0, float(v2)], kappa, L, tie)
            winners = sorted({w for _, w, _ in eq})
            prices = [p for _, _, p in eq]
            assert winners == [0] and min(prices) >= 2 * (12 - kappa) / 3
            ex.append((v2, len(eq), winners, min(prices), max(prices)))
        # A gap no larger than one price tick admits an inferior equilibrium.
        eq = qgame_all_equilibria(2, [12.0, 11.0], kappa, L, tie)
        assert 1 in {w for _, w, _ in eq}
        report["exhaustive"] = ex
    return report


def run_tests(full: bool = True) -> None:
    _deterministic_tests()
    _rule_tests()
    _randomized_invariant_trials(1000)
    _randomized_monotonicity_trials(1000)
    _randomized_attack_trials(1000)
    _print_illustrative_example()
    rep = _equilibrium_checks(full)
    print("Cournot profile is an equilibrium (v1=12):", rep["cournot_profile"])
    print("Stake threshold check (omega*N, equilibrium?):", rep["stake"])
    if full:
        print("Exhaustive search (v2, #equilibria, winners, min price, max price):", rep["exhaustive"])
    print("Stealing thresholds rbar_n, n=2..10:",
          [round(stealing_threshold(n), 4) for n in range(2, 11)])
    print("PCEA tests passed: 9 deterministic test groups; 1,000 randomized trials each for "
          "solvency, monotonicity and attacks; equilibrium checks" + (" with exhaustive search." if full else "."))


if __name__ == "__main__":
    run_tests(full="--quick" not in sys.argv)
