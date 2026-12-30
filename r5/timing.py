"""Exact timing classification. Python 3.11+ with NumPy."""
from fractions import Fraction as F
from itertools import product
from math import lcm
from collections import Counter
import numpy as np

B = (0,1)
P = list(product(B, repeat=2))
X = list(product(range(4),repeat=2))
N = list(product(B,repeat=3))
bits = list(product(B,repeat=4))
plans = list(product(bits,repeat=2))
ix = np.arange(16)
ij = np.array([[2*f[x]+g[y] for x,y in X] for f,g in plans])


def sample_times():
    # S=1. All comparisons use D or H=D+G versus a+b*L, 1<=a+b<=4.
    lines = [(k-b,b) for k in range(1,5) for b in range(k+1)]
    cuts = sorted({F(c-a,b-d) for a,b in lines for c,d in lines
                   if b!=d and F(c-a,b-d)>=1})
    assert cuts[0]==1
    for lo,hi in zip(cuts, cuts[1:]+[cuts[-1]+2]):
        for r in (lo,(lo+hi)/2):
            thresholds = sorted({a+b*r for a,b in lines})
            edges = [F(0),*thresholds,thresholds[-1]+3]
            # Enumerate half-open bins [left,right); include shared bin D<H.
            for i in range(len(edges)-1):
                d = (2*edges[i]+edges[i+1])/3
                for j in range(i,len(edges)-1):
                    h = (edges[j]+2*edges[j+1])/3
                    yield (F(1),r,h-d,d)


def table(times):
    unit = lcm(*(v.denominator for v in times))
    s,l,g,d = (int(v*unit) for v in times)
    size = (s,l)
    def score(x,y,i,j,z):
        # z: first split. i,j: local stay indicators.
        total = 0
        routes = ((0,z),(1-i,z^(1-j)))
        for server in B:
            work = 0
            for t in B:
                jobs = [size[P[path][t]] for path,route in zip((x,y),routes[t]) if route==server]
                if len(jobs)==1:
                    total += 2*(work+jobs[0]<=d)
                if len(jobs)==2:
                    total += sum(work+v<=d for v in jobs)+2*(work+sum(jobs)<=d)
                work = max(0,sum(jobs)-g)
        return total
    return bytes(score(x,y,i,j,z) for x,y in X for i,j,z in N)


def matrices(key):
    return np.frombuffer(key,dtype=np.uint8).astype(int).reshape(16,4,2)


def classify(key):
    T = matrices(key)
    M = T.max(axis=2)
    cross = M @ np.array([1,-1,-1,1])
    split = T[ix,ij,1]
    E = M[ix,ij]
    covers = (E[:,None,:] <= split[None,:,:]).all(axis=2).any(axis=1)
    return int(cross.min()), int((~covers).sum())


def catalogue():
    classes = {}
    for timing in sample_times():
        k = table(timing)
        classes.setdefault(k,timing)
    return classes

def profiles(T):
    # All first local action functions of first bit; second via switch.
    return np.concatenate([T[ix,ij,np.array([a[P[x][0]]^b[P[y][0]] for x,y in X])] for a,b in product(P,repeat=2)])


def extended(key):
    # Local relabellings can align all binary cross differences. A cover
    # can choose the first routes from own first types, still causally.
    T = matrices(key)
    M = T.max(axis=2)
    cross = M @ np.array([1,-1,-1,1])
    signs = (1-2*(ij//2))*(1-2*(ij%2))
    aligned = ((signs*cross)>=0).all(axis=1).any()
    C = np.unique(profiles(T),axis=0)
    uncovered = sum(not (C>=v).all(axis=1).any() for v in np.unique(M[ix,ij],axis=0))
    return int(aligned), uncovered


if __name__ == "__main__":
    import sys
    classes = catalogue()
    assert len(classes)==81
    print("id,S,L,G,D,long_feasible,min_cross,missing_split_masks,alignable,missing_general_vectors,status")
    for i,(k,t) in enumerate(classes.items()):
        cross,miss = classify(k)
        align,left = (1,0) if cross>=0 and not miss else extended(k)
        status = ('R4' if cross>=0 and not miss else
                  'extended' if align and not left else 'open_by_cover')
        print(i,*t,int(t[1]<=t[3]),cross,miss,align,left,status,sep=',')
    # At S=1,L=D=3, H=3+G crosses only integer prefix sums.
    for gap in [F(1,2),*range(1,11)]:
        k=table((1,3,gap,3))
        print('gap',gap,'class',list(classes).index(k),file=sys.stderr)
    print('representatives',len(list(sample_times())),file=sys.stderr)
