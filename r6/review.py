"""R6 stand-alone review, Python >=3.11. No trial imports or solver."""
from fractions import Fraction as F
from itertools import product
from math import sqrt

B = range(2)
H = tuple(product(B,repeat=2))
Z = tuple(product(H,repeat=2))


def pay(S,L,G,D=300,priority=False):
    """Integer times. Twice expected timely count. Ties averaged per job."""
    M = {}
    for ab,cd in Z:
        # ab = local job history A, cd = local job history B
        sizes = [(S,L)[i] for i in ab+cd]
        for aa,bb in Z:
            route = aa+bb
            count = 0
            for i in range(4):
                same = [j for j in range(4) if route[j]==route[i]]
                prior = sum(sizes[j] for j in same if j%2<i%2)
                peer = sum(sizes[j] for j in same if j!=i and j%2==i%2)
                ahead_cases=(0,peer)
                if priority and peer!=sizes[i]:
                    ahead_cases=(peer,peer) if peer<sizes[i] else (0,0)
                for ahead in ahead_cases:
                    # Both new work and total work must fit their windows.
                    w = sizes[i]+ahead
                    count += w<=D and prior+w<=D+(i%2)*G
            M[ab,cd,aa,bb] = count
    return M


def optimum(M,weights):
    """Enumerate A; for each first observation of B, solve backwards."""
    best = -1
    for u0,u1 in product(range(8),repeat=2):
        # Each A subtree encodes one initial route and two leaf routes.
        A = {}
        for (x,t) in H:
            branch = (u0,u1)[x]
            A[x,t] = (branch>>2, (branch>>t)&1)
        def branch_value(y,b):
            return sum(max(sum(weights[h,yv]*M[h,yv,A[h],(b,b2)] for h in H)
                           for b2 in B) for yv in ((y,0),(y,1)))
        best = max(best,sum(max(branch_value(y,b) for b in B) for y in B))
    return F(best,8*sum(weights.values()))


def dist(a,b):
    return {(h,k):i*j for h,i in zip(H,a) for k,j in zip(H,b)}


def iid(e):
    v=[e.denominator-e.numerator,e.numerator]*2
    return dist(v,v)


def markov(old):
    v=[1-int(old),int(old)]
    for _ in range(5):
        v=[91*v[i]+9*v[1-i] for i in B]
    return [v[x]*(91 if x==y else 9) for x,y in H]


def born(M,w,A,Bob,n):
    """Real matrices in row-major order. Alice observable has denominator sqrt(n).
    Tr(P^T Q)/2 on Phi+; return score as r + k/sqrt(n).
    """
    for m,scale in [(t,n) for t in A]+[(t,1) for t in Bob]:
        z,x,u,v=m
        assert z==-v and x==u and z*z+x*x==scale
    # Compute Bob's projectors and contract separately with I and Alice's numerator.
    base=signal=F(0)
    for ((x,t),(y,s)),p in w.items():
        for a,b in H:
            pb=[F(i+(-1)**b*j,2) for i,j in zip((1,0,0,1),Bob[y])]
            r=F(pb[0]+pb[3],4)
            k=(-1)**a*sum(i*j for i,j in zip(A[x],pb))/4
            assert r==F(1,4) and k*k<=n*r*r
            # Keep the chosen server for unchanged job size.
            ar=(a,a if x==t else 1-a)
            br=(b,b if y==s else 1-b)
            term=M[(x,t),(y,s),ar,br]*p
            base+=r*term
            signal+=k*term
    denom=8*sum(w.values())
    return base/denom,signal/denom


def case(M,w,settings,label):
    c=optimum(M,w)
    a,b=born(M,w,*settings)
    n=settings[2]
    q=float(a)+float(b)/sqrt(n)
    assert c>a and b>0
    wins=b*b>n*(c-a)**2
    print(label, 'C=',c,'Q=',a,'+',b,'/sqrt',n,'wins=',wins)
    print(' C,Q,gain_pp,Vcrit: %.10f %.10f %.10f %.10f' %
          (100*c,100*q,100*(q-float(c)),float(c-a)*sqrt(n)/float(b)))
    return c,a,b,wins


# X,Z settings entered as actual matrices, not correlations.
primary = (((-2,-1,-1,2),(1,-2,-2,-1)), ((0,1,1,0),(1,0,0,-1)),5)
secondary = (((-F(8,17),F(15,17),F(15,17),F(8,17)),
              (-F(13,85),-F(84,85),-F(84,85),F(13,85))),
             ((0,1,1,0),(F(3,5),-F(4,5),-F(4,5),-F(3,5))),1)


def main():
    T=pay(100,300,50)
    for pct in (0,1,5,8,9,10):
        e=F(pct,100)
        c,a,b,win=case(T,iid(e),primary,'A e='+str(e))
        assert c==(7-2*e-e*e)/8
        assert a==(24-9*e+e*e)/32 and b==(10-11*e-e*e)/32
        assert win==(pct<9)
    M=pay(80,290,50)
    classical=F(0)
    for u,v in H:
        w=dist(markov(u),markov(v))
        score=optimum(M,w)
        print('B public',u,v,'C=',score)
        classical+=score/4
        if u==v==0:
            c,a,b,win=case(M,w,secondary,'B conditional')
            assert win
            increase=(a+b-c)/4
    print('B aggregate C, Q, gain:',classical,classical+increase,increase)
    assert increase==F(190325410865408082951,5312500000000000000000000)
    # Additional, common fixed dispatch cost for the witness only.
    # Deadlines run from release. Subtract the cost from relative service budget.
    w=iid(F(1,20))
    ref=optimum(T,w)
    assert pay(99,290,50)==T==pay(99,290,50,290)
    for short,long in [(100,300),(99,290)]:
        for delta in [0,1,10,11]:
            a,b=born(pay(short,long,50,300-delta),w,*primary)
            print('A e=.05 S L cost (hundredths)',short,long,delta,
                  'gain vs instant C pp=%.8f'%(100*(float(a-ref)+float(b)/sqrt(5))))
    # Adversarial upper bound for priorities. Each server sees the whole tie
    # and can put its shorter job first. Equal-duration jobs still serialize.
    for short,settings,w in [(99,primary,iid(F(1,20))),
                             (80,secondary,dist(markov(0),markov(0)))]:
        T=pay(short,290,50)
        fast=pay(short,290,50,priority=True)
        assert all(fast[k]>=T[k] for k in T)
        assert fast[(1,0),(1,0),(0,1),(0,1)]==6
        assert all(0<=v<=8 for v in fast.values())
        c=optimum(fast,w)
        a,b=born(fast,w,*settings)
        print('Short-first S',short,'C',c,'vs given witness',float(a)+float(b)/sqrt(settings[2]))
        if short==99:
            # Even if only classical queues get favorable tie priority.
            assert c==F(5519,6400)
            a,b=born(pay(99,290,50,290),w,*settings)
            assert c>a and b*b>5*(c-a)**2
            print('A fair queue, extra .10 vs priority C: gain pp',100*(float(a-c)+float(b)/sqrt(5)))
        else:
            assert c>a+b
    assert optimum(pay(100,300,100),iid(F(0)))==1
    print('G=1 e=0 perfect causal classical score confirmed.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main()
