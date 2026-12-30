"""R4. Exact FCFS certificate. Run with Python >=3.11, without -O."""
from itertools import product
from pathlib import Path
from runpy import run_path

P = ('00','01','10','11')
X = tuple(product(P,repeat=2))
bits = (0,1)


def reward(x,y,a,b):
    """Twice the expected timely count, via work left at t=1."""
    score = 0
    for server in '01':
        backlog = 0
        for t in bits:
            sizes = [1+2*int(h[t]) for h,r in ((x,a),(y,b)) if r[t]==server]
            if len(sizes)==1:
                score += 2*(backlog+sizes[0]<=3)
            if len(sizes)==2:
                score += sum(backlog+v<=3 for v in sizes)
                score += 2*(backlog+sum(sizes)<=3)
            backlog = max(0, sum(sizes)-1)
    return score


def route(first, stay):
    return str(first)+str(first if stay else 1-first)


def value(x,y,i,j,z):
    return reward(x,y,route(0,i),route(z,j))


def m(x,y,i,j):
    return max(value(x,y,i,j,z) for z in bits)


def audit_r3():
    """Recompute independently. Use the old implementation only for comparison."""
    old = run_path(str(Path(__file__).resolve().parents[1]/'r3'/'verify.py'))
    prior = old['verify_table']()
    for x,y in X:
        swap = reward(x,y,'01','10')
        assert swap == 8-2*(int(x[0])*int(y[1])+int(y[0])*int(x[1]))
        best = max(reward(x,y,a,b) for a,b in X)
        split = max(reward(x,y,'0'+a,'1'+b) for a,b in product('01',repeat=2))
        assert split == best == swap + 2*int({x,y} == {'10','01'})
        for a,b in X:
            count = reward(x,y,a,b)
            assert count == 2*prior[x,y,a,b]
            assert count == reward(x,y,flip(a),flip(b))
            assert count == reward(y,x,b,a)
            for u,v,r,s in ((x,y,a,b),(y,x,b,a)):
                i,j = int(r[0]==r[1]),int(s[0]==s[1])
                excess = count-swap
                if (u,v)==('10','01'):
                    assert excess <= 2*j
                if (u,v)==('00','01'):
                    assert excess <= 0 and excess <= 2*(i-j)
                if (u,v)==('00','11'):
                    assert excess <= -2*i
    print('R3: 256 entries match. Six bounds, split-first oracle and symmetries verified.')


def flip(route_string):
    return ''.join('1' if c=='0' else '0' for c in route_string)


def prove():
    # Entries are twice expected timely counts, ordered by the 16 pairs in X.
    envelope, feasible, cross = {}, {}, []
    for x,y in X:
        v = [m(x,y,i,j) for i,j in product(bits,repeat=2)]
        cross.append(v[0]+v[3]-v[1]-v[2])
    assert min(cross) >= 0
    print('Cross differences (x-major, 00 01 10 11):', cross)
    # A bit per local path. A 1 means stay on own initial server.
    for mask in product('01',repeat=8):
        f = dict(zip(P,map(int,mask[:4])))
        g = dict(zip(P,map(int,mask[4:])))
        code = ''.join(mask)
        envelope[code] = tuple(m(x,y,f[x],g[y]) for x,y in X)
        feasible[code] = tuple(value(x,y,f[x],g[y],1) for x,y in X)
    def covers(v,w):
        return all(a>=b for a,b in zip(v,w,strict=True))
    # Precompute one replacement for the ENTIRE score vector. No remote lookup.
    replacements = {}
    for k,v in envelope.items():
        replacement = next((h for h,w in feasible.items() if covers(w,v)), None)
        assert replacement is not None, k
        replacements[k] = replacement
    vectors = set(envelope.values())
    frontier = {v for v in vectors if not any(w!=v and covers(w,v) for w in vectors)}
    assert frontier.issubset(set(feasible.values()))
    print('Causal covers:', len(replacements), 'of', len(envelope))
    print('Distinct envelope vectors:',len(vectors),'undominated:',len(frontier))
    print('Same-mask split insufficient:',sum(feasible[k]!=v for k,v in envelope.items()))
    # Independent R3 bound. Each conditional source law is a nonnegative
    # combination of (00), (11), (00 + 10), (11 + 01), in path coordinates.
    rays = ((1,0,0,0),(0,0,0,1),(1,0,1,0),(0,1,0,1))
    for a,b in product(rays, repeat=2):
        weights = [i*j for i,j in product(a,b)]
        def score(v):
            return sum(w*c for w,c in zip(weights,v,strict=True))
        assert score(feasible['00000000']) == max(map(score,vectors))
    print('SWAP optimal on all 16 product generators.')
    k = X.index(('10','01'))
    assert feasible['00000000'][k] == 6 < feasible['11111111'][k] == 8
    print('Outside the cone: known (10,01) gives 3 jobs for SWAP, 4 for fixed split.')
    return replacements


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O to execute all assertions")
    audit_r3()
    mapping = prove()
    import sys
    if '--csv' in sys.argv:
        print('envelope,causal_cover')
        for key in sorted(mapping):
            print(key + ',' + mapping[key])
