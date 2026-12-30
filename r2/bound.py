import numpy as np
from scipy.optimize import linprog
from itertools import product
from check import pairs, points

# Relax to one simultaneous no-signalling box on entire input histories.
idx = np.arange(256).reshape((4,)*4)
A, b = [], []
def row(pos, neg=None):
    z = np.zeros(256)
    z[pos] = 1
    if neg is not None:
        z[neg] = -1
    A.append(z)
    b.append(float(neg is None))

for i,j in product(range(4),repeat=2):
    row(idx[i,j])
    for k in range(4):
        if j:
            row(idx[i,j,k,:],idx[i,0,k,:])
        if i:
            row(idx[i,j,:,k],idx[0,j,:,k])

for s,t in [(10,10),(10,20),(20,10),(20,20),(19,19)]:
    def wt(x,s):
        return s if x[0]==x[1] else 20-s
    c = [wt(x,s)*wt(y,t)*points(x,y,a,d,1,3) for x,y,a,d in product(pairs,repeat=4)]
    res = linprog(-np.array(c), A_eq=A, b_eq=b, method='highs')
    assert res.success
    dual = -res.eqlin.marginals
    for scale in range(1,101):
        m = np.rint(dual*scale).astype(np.int64)
        if all(sum(int(v)*int(row[j]) for v,row in zip(m,A)) >= scale*cost
               for j,cost in enumerate(c)):
            assert sum(int(v)*int(w) for v,w in zip(m,b)) == 11200*scale
            print(s,t, 'certified upper numerator / scale', m @ np.array(b,dtype=np.int64), scale)
            break
    else:
        raise ValueError("No exact certificate found")
    print('LP optimum', -res.fun)
