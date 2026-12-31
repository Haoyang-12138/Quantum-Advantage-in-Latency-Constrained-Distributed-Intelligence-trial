"""Python 3, standard library. Exact classical counts and Bloch-vector checks."""
from itertools import product
from math import sqrt,hypot
from time import process_time
t=process_time()
B=range(2)
def rows():
    for a in product(B,repeat=2):
        for b in product(B,repeat=2):
            for c in product(B,repeat=4):
                # b deterministic given y, hence absorbed into c[y,z]
                yield tuple(sum((a[x]^o)==x*j for x,y,z in product(B,repeat=3)
                                for o,j in [(b[y],y) if k==0 else (c[2*y+z],z)])
                            for k in B)
v=list(rows())
print("strategies, max per stage /8, max sum /16",len(v),max(i for i,j in v),max(j for i,j in v),max(i+j for i,j in v))
for g in [0,.5,.8,2/sqrt(5),3/sqrt(10),1]:
    f=sqrt(1-g*g)
    # Phi+ in XZ plane. Alice axes (Z +/- X)/sqrt(2).
    def dot(u,v): return sum(i*j for i,j in zip(u,v))
    def axis(y): return (1-y,y)
    A=[(1/sqrt(2),(-1)**x/sqrt(2)) for x in B]
    def win(k,reset):
        total=0
        for x,y,z in product(B,repeat=3):
            j=y if k==0 else z
            if reset:
                # project at intermediate direction, reuse sign for both
                vec=tuple(g*i+f*l for i,l in zip(axis(y),axis(1-y)))
            else:
                scale=g if k==0 else (1 if z==y else f)
                vec=tuple(scale*i for i in axis(j))
            total+=(1+(-1)**(x*j)*dot(A[x],vec))/16
        return total
    for reset in [False,True]:
        u,w=[win(k,reset) for k in B]
        print("reset" if reset else "weak",*(round(i,9) for i in (g,u,w,(u+w)/2)))
        bound=.5+(sqrt(5)/8 if reset else (1+sqrt(5))/(8*sqrt(2)))
        assert (u+w)/2 <= bound+1e-12
print("CPU seconds",process_time()-t)
