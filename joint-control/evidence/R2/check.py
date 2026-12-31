import time
start=time.process_time()
import numpy as np
from math import sqrt
from itertools import product
from fractions import Fraction as F
# rational coordinates rounded to 6 decimals, exact enclosure by squaring
M=10**6
a,b,c=923880,707107,382683
assert (4*(a-1)**2-2*M*M)**2<2*M**4<(4*(a+1)**2-2*M*M)**2
assert 2*(b-1)**2<M*M<2*(b+1)**2
assert (2*M*M-4*(c+1)**2)**2<2*M**4<(2*M*M-4*(c-1)**2)**2
u=np.array([[M,0],[a,c],[b,b],[c,a],[0,M],[-c,a],[-b,b],[-a,c]],dtype=np.int64)
# axes modulo sign. exploit D8 symmetry of optimal local center.
grid=np.array([(i,j) for i in range(201) for j in range(i+1)],dtype=np.int64)*10000
best=10**18
for z in np.array_split(grid,80):
    cost=[]
    for s in [-1,1]:
        v=z[:,None,:]-s*u
        cost.append(sum(np.minimum(((v-w)**2).sum(2),((v+w)**2).sum(2)) for w in u))
    best=min(best,int(np.minimum(*cost).sum(1).min()))
terminal=2*(F(best,64*M*M)-F(41,M)-F(1,20000))
S=np.array(list(product([-1,1],repeat=8)))@u
from math import isqrt
first=2-2*(F(isqrt(int((S*S).sum(1).max()))+1,8*M)+F(2,M))**2
k=F(int(abs(u[:,0]).sum()),8*M)-F(2,M)
Q=5-4*k-(1-k)**2
print('integer',best,'C1>=',float(first),'C2>=',float(terminal),'Q1pair<=',float(Q))
assert first+terminal-Q>F(11399,100000)
# direct enumeration of joint output probabilities using two independent singlets
v=np.arange(16)*np.pi/8
U=np.column_stack((np.cos(v),np.sin(v)))
x,y,z,w=np.indices((16,)*4).reshape(4,-1)
dot=lambda x,y:(x*y).sum(1)
def evaluate(mode):
    total=0
    mass=0
    for i,j in product([-1,1],repeat=2):
        A=i*U[x];B=j*U[y];V=A+B
        da=dot(A,U[z]);db=dot(B,U[w])
        ta=abs(da)<1e-10;tb=abs(db)<1e-10
        for l,m in product([-1,1],repeat=2):
            p=(1-i*j*dot(U[x],U[y]))/4
            p*=np.where(ta,.5,(l*da<0).astype(float))*np.where(tb,.5,(m*db<0).astype(float))
            if mode=='reuse':
                # Rotate each local first emission counterclockwise 90 degrees.
                for tie,out,prior,axis in [(ta,l,A,U[z]),(tb,m,B,U[w])]:
                    rot=np.column_stack((-prior[:,1],prior[:,0]))
                    p*=np.where(tie,2.*(out*dot(rot,axis)>0),1.)
            if mode=='reserve':p*=np.where(ta&tb,1-l*m*dot(U[z],U[w]),1)
            T=V+l*U[z]+m*U[w]
            total+=(p*(dot(V,V)+dot(T,T))).mean()
            mass+=p.mean()
    assert abs(mass-1)<1e-10
    return total
q=evaluate('fair');r=evaluate('reserve')
assert q<=float(Q) and abs(q-r-1/64)<1e-10
print('fair, reserve',q,r,'gap>=',float(first+terminal-Q+F(1,64)))
# feasible waiter A waits only in stage 2, B acts greedily; A sees all
# B first map mirrored, ties (+ for A,- for B).
def policy(skip,wait):
    A=U[x]*np.sign(np.cos(v[x]-np.pi/16))[:,None]
    B=-U[y]*np.sign(np.cos(v[y]-np.pi/16))[:,None]
    V=A+B
    da=dot(A,U[z]);db=dot(B,U[w])
    la=np.where(da>1e-10,-1,1);lb=np.where(db< -1e-10,1,-1)
    if skip:
        la=np.where(abs(da)<1e-10,0,la);lb=np.where(abs(db)<1e-10,0,lb)
    if wait:la=np.where(dot(V+lb[:,None]*U[w],U[z])>0,-1,1)
    T=V+la[:,None]*U[z]+lb[:,None]*U[w]
    return (dot(V,V)+dot(T,T)).mean(),(1.*(la==0)+(lb==0)).mean()
for sw in [(False,False),(True,False),(False,True)]:
    print('skip, wait',sw,'base loss, skips',policy(*sw))
print('CPU',time.process_time()-start)


reuse=evaluate('reuse')
print('reuse first sign on ties',reuse,'difference vs reserve',reuse-r)
assert abs(reuse-r)<1e-10
print('final CPU',time.process_time()-start)
