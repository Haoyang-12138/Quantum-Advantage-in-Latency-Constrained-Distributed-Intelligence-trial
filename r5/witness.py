"""Stand-alone exact verification. Python >=3.11. No optimizer or R4 imports."""
from fractions import Fraction as F
from itertools import product
from math import sqrt

B = (0,1)
paths = tuple(product(B,repeat=2))
inputs = tuple(product(paths, repeat=2))
plans = tuple(product(B,repeat=6))


def table(S,L,G,D=3):
    # Sum timely job counts over four independent FCFS tie orders.
    # Divisor 16 = 4 orders times 4 jobs.
    def score(x,y,a,b):
        total = 0
        for tie in paths:
            end = [0,0]
            for t in B:
                now = t*G
                for router in (tie[t],1-tie[t]):
                    j = (a,b)[router][t]
                    service = (S,L)[(x,y)[router][t]]
                    end[j] = max(now,end[j])+service
                    total += end[j] <= now+D
        return total
    return {(x,y,a,b):score(x,y,a,b) for x,y in inputs for a,b in inputs}


def routes(f,x):
    # Only the current bit at t=0. Both local bits at t=G.
    return (f[x[0]], f[2+2*x[0]+x[1]])


def classical(T):
    return [(tuple(T[x,y,routes(f,x),routes(g,y)] for x,y in inputs),f,g)
            for f,g in product(plans,repeat=2)]


def best(C,w):
    score,f,g = max((sum(i*j for i,j in zip(v,w)),f,g) for v,f,g in C)
    return F(score,16*sum(w)),f,g


def weight(a,b):
    return tuple(i*j for i,j in product(a,b))


def witness(T,w,alice,bob,n):
    # Phi+; real unit X,Z directions, Alice's integer vectors / sqrt(n),
    # Bob's vectors rational. Output 0 = eigenvalue +1. Expected score
    # = baseline + V * coefficient / sqrt(n). No discarded outcomes.
    assert all(i*i+j*j==n for i,j in alice)
    assert all(i*i+j*j==1 for i,j in bob)
    avg,coeff=F(0),F(0)
    for (x,y),p in zip(inputs,w):
        dot = sum(i*j for i,j in zip(alice[x[0]],bob[y[0]]))
        for a,b in paths:
            ar = (a,a^x[0]^x[1])
            br = (b,b^y[0]^y[1])
            term = F(T[x,y,ar,br]*p, 64*sum(w))
            avg += term
            coeff += term*dot*(1 if a==b else -1)
    return avg,coeff


def audit(C,T,w,A,Bob,n):
    c,f,g=best(C,w)
    avg,k=witness(T,w,A,Bob,n)
    assert k>0 and c>avg
    threshold2=n*((c-avg)/k)**2
    print('C',c,'plan',''.join(map(str,f+g)),'baseline',avg,'coefficient',k,'n',n)
    print('percent C, Q, difference pp, V critical:',
          *(f'{v:.10f}' for v in (100*c,100*(avg+k/sqrt(n)),100*(avg+k/sqrt(n)-c),sqrt(threshold2))))
    return threshold2, c, avg, k


def primary():
    T=table(1,3,F(1,2))
    assert T==table(F(99,100),F(29,10),F(1,2))
    C=classical(T)
    assert len(C)==4096
    A=((-1,-2),(-2,1))
    Bob=((1,0),(0,1))
    for e in (0,1,5,8,9,10):
        print('Independent second long probability',e,'percent')
        v=(100-e,e,100-e,e)
        th,c,avg,k=audit(C,T,weight(v,v),A,Bob,5)
        assert (th<1)==(e<=8)
        if e==0:
            assert (c,avg,k)==(F(7,8),F(3,4),F(5,16))
            assert th==F(4,5)
            assert F(9,10)**2>th
        if e==5:
            assert F(95,100)**2<th<F(96,100)**2
    # Check a continuum of full-support priors. All score differences
    # are quadratic in e. Bound classical strategies on [0,1/10] via
    # Bernstein coefficients, without assuming the grid caught an optimum.
    W=[weight(u,u) for u in ((1,0,1,0),(19,1,19,1),(9,1,9,1))]
    def bern(v):
        a,m,b=v
        return (a,2*m-(a+b)/2,b)
    def target(e):
        return (7-2*e-e*e)/8
    edges=(F(0),F(1,20),F(1,10))
    achieved=False
    for v,f,g in C:
        delta=[target(e)-F(sum(p*r for p,r in zip(w,v)),16*sum(w)) for e,w in zip(edges,W)]
        assert min(bern(delta))>=0
        achieved |= all(i==0 for i in delta)
    assert achieved
    for e,w in zip(edges,W):
        a,k=witness(T,w,A,Bob,5)
        assert a==(6-F(9,4)*e+e*e/4)/8
        assert k==(10-11*e-e*e)/32
    print('Exact polynomial check passed on [0,0.10].')


def markov():
    # S=.8, L=2.9, G=.5, D=3; two identical independent sources.
    T=table(F(4,5),F(29,10),F(1,2))
    C=classical(T)
    def law(u):
        p=100**5+(-1)**u*82**5
        q=2*100**5-p
        return (91*p,9*p,9*q,91*q)
    A=((F(15,17),-F(8,17)),(-F(84,85),-F(13,85)))
    Bob=((1,0),(-F(4,5),F(3,5)))
    print('Markov s=.91 d=5, conditional public 00')
    th,c,avg,k=audit(C,T,weight(law(0),law(0)),A,Bob,1)
    assert F(998,1000)**2<th<1
    global_c=sum(best(C,weight(law(i),law(j)))[0] for i,j in paths)/4
    gain=(avg+k-c)/4
    print('unconditional classical',global_c,'exact gain',gain)
    print('percent C, Q, difference pp:',*(f'{v:.10f}' for v in
          (100*global_c,100*(global_c+gain),100*gain)))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    primary()
    markov()
