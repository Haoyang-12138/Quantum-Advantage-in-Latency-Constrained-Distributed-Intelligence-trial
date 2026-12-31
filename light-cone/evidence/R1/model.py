"""R1 training. Run in this directory with python model.py."""
import os, time, json, hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'trial'))
from prepare import DATA,verify

V,H=95,80
seeds=(17,43,97)
def data():
    s=verify(DATA.read_bytes())[:120606]
    assert s.index('CHAPTER X.')==109295
    x=np.frombuffer(s.encode(),np.uint8).astype(int)-32
    assert x.min()>=0 and x.max()<V
    return x[:109295],x[109295:]

def init(seed):
    r=np.random.default_rng(seed)
    w=lambda n,m:r.normal(0,n**-.5,(n,m))
    return [w(V,H),w(H,H),np.zeros(H),w(H,H),w(H,H),np.zeros(H),
            w(H,V),np.zeros(V),w(H,V),np.zeros(V)]

def lower(p,x,a):
    return np.tanh(p[0][x]+a@p[1]+p[2])

def upper(p,a,b):
    return np.tanh(a@p[3]+b@p[4]+p[5])

def loss(p,x):
    a=b=np.zeros(H)
    losses=[]
    for i,j in zip(x,x[1:]):
        a=lower(p,i,a)
        b=upper(p,a,b)
        z=b@p[8]+p[9]
        losses.append(np.logaddexp.reduce(z)-z[j])
    return float(np.mean(losses))

def grad(p,x,y,a,b):
    A=[a]; B=[b]
    for i in x:
        A.append(lower(p,i,A[-1]))
        B.append(upper(p,A[-1],B[-1]))
    stack=lambda l:np.concatenate(l)
    def head(h,m,n,scale):
        u=stack(h[1:])
        z=u@m+n
        z=np.exp(z-z.max(1,keepdims=True))
        z/=z.sum(1,keepdims=True)
        z[np.arange(y.size),y.ravel()]-=1
        z*=scale/y.size
        return (z@m.T).reshape(len(x),len(a),H),u.T@z,z.sum(0)
    da,ga,ha=head(A,p[6],p[7],.3)
    db,gb,hb=head(B,p[8],p[9],1.)
    for t in reversed(range(len(x))):
        db[t]*=1-B[t+1]**2
        da[t]+=db[t]@p[3].T
        da[t]*=1-A[t+1]**2
        if t:
            db[t-1]+=db[t]@p[4].T
            da[t-1]+=da[t]@p[1].T
    u,v=stack(da),stack(db)
    emb=np.zeros_like(p[0])
    np.add.at(emb,x.ravel(),u)
    return [emb,stack(A[:-1]).T@u,u.sum(0),stack(A[1:]).T@v,
            stack(B[:-1]).T@v,v.sum(0),ga,ha,gb,hb],A[-1],B[-1]

def train(seed,tr,dev):
    p=init(seed)
    m=[np.zeros_like(z) for z in p]
    v=[np.zeros_like(z) for z in p]
    lanes=tr[:len(tr)//32*32].reshape(32,-1).T
    step=0
    scores=[]
    for epoch in range(5):
        a=b=np.zeros((32,H))
        for t in range(0,len(lanes)-32,32):
            g,a,b=grad(p,lanes[t:t+32],lanes[t+1:t+33],a,b)
            step+=1
            clip=max(1.,np.sqrt(sum((z*z).sum() for z in g)))
            for i,d in enumerate(g):
                d/=clip
                m[i]=.9*m[i]+.1*d
                v[i]=.999*v[i]+.001*d*d
                p[i]-=.003*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
        score=loss(p,dev)
        if not scores or score<min(scores):
            np.savez(f'weights{seed}.npz',*p)
        scores.append(score)
        print(seed,epoch+1,score,flush=True)
    return scores

def saved(seed):
    with np.load(f'weights{seed}.npz') as f:
        return [f[k] for k in f.files]

if __name__=='__main__':
    tr,dev=data()
    uni=np.bincount(tr,minlength=V)+1
    bi=np.bincount(tr[:-1]*V+tr[1:],minlength=V*V).reshape(V,V)+1
    out={'numpy':np.__version__,'python':sys.version.split()[0],
         'unigram':float(-np.log(uni[dev[1:]]/uni.sum()).mean()),
         'bigram':float(-np.log(bi[dev[:-1],dev[1:]]/bi.sum(1)[dev[:-1]]).mean())}
    for seed in seeds:
        scores=train(seed,tr,dev)
        p=saved(seed)
        assert loss(p,dev)==min(scores)
        out[seed]=dict(curve=scores,best=int(np.argmin(scores))+1,
          weights_sha256=hashlib.sha256(b''.join(z.tobytes() for z in p)).hexdigest())
        out['cpu_s']=time.process_time()
        Path('training.json').write_text(json.dumps(out,indent=2)+'\n')
