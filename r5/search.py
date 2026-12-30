"""Optional diagnostic. Floating-point search, not the final certificate."""
from timing import *
def first(T, W): # W Nx16
    firstbits=np.array([2*P[x][0]+P[y][0] for x,y in X])
    V=T[ix,ij]
    mean=(V[:,:,0]+V[:,:,1])/2
    diff=(V[:,:,0]-V[:,:,1])/2
    A,B0,C,D=[W@(diff*(firstbits==k)).T for k in range(4)]
    s,t=A**2+B0**2,C**2+D**2
    u,v=2*A*B0,2*C*D
    with np.errstate(invalid='ignore',divide='ignore'):
        z=np.where(u*v<0,(v*v*s-u*u*t)/(u*v*(u-v)),0.)
    z=np.clip(z,-1,1)
    b=np.sqrt(np.maximum(0,s+u*z))+np.sqrt(np.maximum(0,t+v*z))
    Q=W@mean.T+b
    return Q,z


def search(W):
    classes=list(catalogue())
    for k in (7,8,18,57,58,59,66,68,78,79):
        T=matrices(classes[k])
        C=np.unique(profiles(T),axis=0)
        cl=(W@C.T).max(axis=1)
        q,z=first(T,W)
        err=q-cl[:,None]
        r,h=np.unravel_index(err.argmax(),err.shape)
        print(k, 'best sampled gain in pp',round(err[r,h]*12.5,8),'mask',h,'row',r, 'dot', z[r,h])


if __name__=='__main__':
    rng=np.random.default_rng(40)
    paths=rng.dirichlet(np.ones(4),size=(2,3000))
    W=(paths[0][:,:,None]*paths[1][:,None,:]).reshape(-1,16)
    print('Random diagnostic')
    search(np.r_[np.ones((1,16))/16,W,rng.dirichlet(np.ones(16),size=500)])
    def iid_paths(A):
        A=np.array(A)
        A=A/A.sum(axis=1,keepdims=True)
        return (A[:,:,None]*A[:,None,:]).reshape(-1,16)
    print('Independent paths with equal laws')
    search(iid_paths([[i,j,k,12-i-j-k] for i,j,k in product(range(13),repeat=3) if i+j+k<=12]))
    print('Conditional Markov')
    def mark(s,d,u):
        p=(1+(-1)**u*(2*s-1)**d)/2
        return [p*s,p*(1-s),(1-p)*(1-s),(1-p)*s]
    search(iid_paths([mark(s,d,u) for s in np.arange(.5,1,.01) for u in B for d in (1,2,3,4,5,10,30)]))
