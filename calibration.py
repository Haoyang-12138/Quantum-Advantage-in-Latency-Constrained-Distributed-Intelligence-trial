"""Reproduce R1. One fresh pair, binary decisions, an exogenous Markov source."""
from itertools import product
from math import isclose, sqrt


def scores(delay, stay=.95, visibility=.9):
    """Return optimal classical, ideal quantum, and achievable fallback scores."""
    p = (1 + (2 * stay - 1)**delay) / 2
    q = 1 - p
    # Relabel each local bit relative to its publicly known old value.
    weights = (p, q)
    classical = max(
        sum(weights[x]*weights[y] for x, y in product(range(2), repeat=2)
            if a[x] ^ b[y] == x*y)
        for a in product(range(2), repeat=2)
        for b in product(range(2), repeat=2)
    )
    # Optimize the dot product t of Bob's two unit vectors. For fixed t,
    # Alice aligns each vector with the corresponding weighted row sum.
    s = p*p + q*q
    t = min(1., (p*p - q*q)/(2*p*q)) if q else 1.
    bias = p*sqrt(s + 2*p*q*t) + q*sqrt(max(0., s - 2*p*q*t))
    theory = sqrt(2)*s if p*p < .5 else 2*classical - 1
    assert isclose(bias, theory, abs_tol=1e-12)
    return classical, (1+bias)/2, max(classical, (1+visibility*bias)/2)


if __name__ == "__main__":
    print("delay,classical_pct,ideal_pct,fallback_pct,gain_pp")
    for d in (1, 5, 8, 9, 10, 15, 18, 19, 20, 30, 50, 1000):
        c, ideal, mix = scores(d)
        print(f"{d},{100*c:.4f},{100*ideal:.4f},{100*mix:.4f},{100*(mix-c):.4f}")
    for threshold in (0., .01):
        first = next(d for d in range(1, 1001)
                     if scores(d)[2] - scores(d)[0] > threshold + 1e-12)
        print(f"First gain above {100*threshold:g} pp: d={first}")
