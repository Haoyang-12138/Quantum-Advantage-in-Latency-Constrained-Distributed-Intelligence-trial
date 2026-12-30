"""R3: verify a distributional certificate using only integer / rational arithmetic."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from runpy import run_path

P = ('00', '01', '10', '11')
PAIRS = tuple(product(P, repeat=2))
TIES = tuple(product((0, 1), repeat=2))
SWAP = ('01', '10')  # route strings for router A, B


def completions(x, y, a, b, tie):
    """Simulate each server in isolation. Tie[t] names the priority router."""
    servers = [[], []]
    for router, (path, route) in enumerate(((x, a), (y, b))):
        for t in (0, 1):
            servers[int(route[t])].append((t, router != tie[t], 1 + 2*int(path[t])))
    good = 0
    for jobs in servers:
        end = 0
        for start, _, size in sorted(jobs):
            end = max(start, end) + size
            good += end <= start + 3
    return good


def verify_table():
    r2 = run_path(str(Path(__file__).resolve().parents[1] / 'r2' / 'check.py'))['points']
    table = {}
    for x, y, a, b in product(P, repeat=4):
        count = sum(completions(x,y,a,b,tie) for tie in TIES)
        r2args = [tuple(map(int,z)) for z in (x,y,a,b)]
        assert count == 2*r2(*r2args, 1, 3)
        table[x,y,a,b] = F(count, 4)
    return table


def verify_certificate(table):
    # Gains in number of jobs over SWAP, before dividing by four.
    for x,y in PAIRS:
        base = table[x,y,*SWAP]
        assert base == 4 - int(x[0])*int(y[1]) - int(y[0])*int(x[1])
        assert max(table[x,y,a,b] for a,b in PAIRS) - base == int({x,y} == {'01','10'})
        for a,b in PAIRS:
            gain = table[x,y,a,b] - base
            stay_a, stay_b = int(a[0]==a[1]), int(b[0]==b[1])
            caps = {('10','01'):stay_b, ('00','01'):min(0,stay_a-stay_b),
                    ('00','11'):-stay_a, ('01','10'):stay_a,
                    ('01','00'):min(0,stay_b-stay_a), ('11','00'):-stay_b}
            assert gain <= caps.get((x,y),0)
    # Outside the cone, known opposite transitions allow fixed split to win.
    assert table['10','01','00','11'] == 4 > table['10','01',*SWAP] == 3
    print("256 payoffs agree with R2. All pointwise bounds passed.")


def weights(stay, d, old):
    # Iterate transitions, independently of the closed form for the snapshot.
    same, total = 1, 1
    s, n = stay.numerator, stay.denominator
    for _ in range(d):
        same, total = same*s + (total-same)*(n-s), total*n
    assert F(same,total) == (1+(2*stay-1)**d)/2
    return [(same if x[0]==old else total-same)*(s if x[0]==x[1] else n-s)
            for x in P]


def all_scores(table):
    # A six-bit plan specifies actions for initial 0,1 and paths 00,01,10,11.
    plans = [dict(zip(P, (f[int(x[0])] + f[2+i] for i,x in enumerate(P))))
             for f in product('01', repeat=6)]
    return [tuple(int(4*table[x,y,f[x],g[y]]) for x,y in PAIRS)
            for f,g in product(plans, repeat=2)]


def evaluate(table, plans, sa, sb, d):
    # Public snapshot may select a different optimal strategy for each conditional law.
    avg, central, conditional = F(0), F(0), []
    for u,v in P:
        wa,wb = weights(sa,d,u),weights(sb,d,v)
        w = dict(zip(PAIRS,(i*j for i,j in product(wa,wb))))
        assert w['10','01'] <= min(w['00','01'], w['00','11'])
        assert w['01','10'] <= min(w['01','00'], w['11','00'])
        best = max(sum(z*f for z,f in zip(w.values(),p)) for p in plans)
        swap = sum(w[x,y]*table[x,y,*SWAP] for x,y in PAIRS)
        assert best == 4*swap
        value = swap/(4*sum(w.values()))
        extra = F(w['10','01']+w['01','10'],4*sum(w.values()))
        avg += value/4
        central += (value+extra)/4
        conditional.append(value)
    assert avg == F(7,8)
    assert central == avg + (1-sa)*(1-sb)/8
    print(sa,sb,d,*(f"{float(100*z):.8f}" for z in [*conditional,avg,central]))


if __name__ == '__main__':
    table = verify_table()
    verify_certificate(table)
    plans = all_scores(table)
    assert len(plans) == 4096
    print("stayA stayB age cond00_pct cond01_pct cond10_pct cond11_pct avg_pct central_pct")
    for a,b in [(19,19),(19,15),(10,10),(20,20),(10,20)]:
        for age in (1,2,5,10,20,50):
            evaluate(table,plans,F(a,20),F(b,20),age)
