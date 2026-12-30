"""R2. Exact integer counts. Python >=3.10, no third-party packages."""
from itertools import product

bits = (0, 1)
pairs = list(product(bits, repeat=2))


def history_check():
    # Two private transitions after each public bit. Stay weight 19, flip 1.
    tables = list(product(bits, repeat=4))
    for u, v in pairs:
        def weight(old, m, x):
            return (19 if old == m else 1) * (19 if m == x else 1)
        games = [(i, j, x*y, weight(u, m, x)*weight(v, n, y))
                 for i, (m, x) in enumerate(pairs)
                 for j, (n, y) in enumerate(pairs)]
        best = max(sum(w for i,j,z,w in games if a[i]^b[j] == z)
                   for a in tables for b in tables)
        assert best == 20**4 - 38**2
        print("R1 public", u, v, best, "/", 20**4)


def points(x, y, a, b, gap, deadline):
    # Twice expected on-time count, averaging fair FCFS order within ties.
    total = 0
    for k in bits:
        free = [0, 0]
        for t in bits:
            for jobs, routes in (((x,a),(y,b)) if not k else ((y,b),(x,a))):
                j = routes[t]
                arrival = t*gap
                free[j] = max(free[j], arrival) + 1 + 2*jobs[t]
                total += int(free[j] <= arrival + deadline)
    return total


def routing(gap, deadline, stay):
    # Each policy: two first actions, then four actions indexed by local history.
    # Recall of own previous action is implicit for each deterministic policy.
    policies = list(product(bits, repeat=6))
    cache = {(x,y,a,b): points(x,y,a,b,gap,deadline)
             for x,y,a,b in product(pairs, repeat=4)}
    def w(x):
        return stay if x[0] == x[1] else 20-stay
    def actions(f,x):
        return f[x[0]], f[2+2*x[0]+x[1]]
    def score(f,g):
        return sum(w(x)*w(y)*cache[x,y,actions(f,x),actions(g,y)]
                   for x,y in product(pairs,repeat=2))
    blind = [f for f in policies if f[2:4] == f[4:]]
    fixed = score((0,)*6,(1,)*6)
    memoryless = max(score(f,g) for f,g in product(blind,repeat=2))
    causal,f,g = max((score(f,g),f,g) for f,g in product(policies,repeat=2))
    # Genie sees both entire input paths before acting, but must obey FCFS.
    offline = sum(w(x)*w(y)*max(cache[x,y,a,b] for a,b in product(pairs,repeat=2))
                  for x,y in product(pairs,repeat=2))
    # Central causal oracle chooses first routes before seeing fresh second jobs.
    central = sum(max(sum(w(x)*w(y)*max(cache[x,y,(i,k),(j,l)] for k,l in pairs)
                          for x,y in product(pairs,repeat=2) if (x[0],y[0]) == old)
                      for i,j in pairs) for old in pairs)
    assert fixed <= memoryless <= causal <= central <= offline <= 12800
    print(gap, deadline, stay, fixed, memoryless, causal, central, offline, ''.join(map(str,f)), ''.join(map(str,g)))


if __name__ == "__main__":
    history_check()
    print("gap deadline stay/20 fixed forgetful causal central offline policyA policyB (scores /12800)")
    for args in product((1, 6), (3, 4), (10, 19)):
        routing(*args)
