import sys
sys.path.insert(0,'../R1')
from model import *
from check import bench,generate,tail
import csv
from itertools import product
from statistics import median
from math import ceil
plan=json.loads(Path('plan.json').read_text())
log=json.loads(Path('../R1/training.json').read_text())
cfg=json.loads(Path('cost.json').read_text()) if Path('cost.json').exists() else None
classes=['batch','stream','adapt','early']
# adapt = adaptive batch, early = adaptive stream
def draft(p,a,g):
    z=a@p[6]+p[7]
    return int((z+g).argmax()),np.exp(z-z.max()).sum()<=2

def profile(p):
    h=np.ones(H); g=np.ones(V)
    return [bench(lambda:lower(p,4,h)),bench(lambda:upper(p,h,h)),
            bench(lambda:tail(p,h,h,g)),bench(lambda:draft(p,h,g))]

def blocks(p,x,tape,k,adaptive):
    a=b=np.zeros(H)
    for token in x[:-1]:
        a=lower(p,token,a)
        b=upper(p,a,b)
    token=x[-1]
    out=[]; events=[]; used=0
    while len(out)<128:
        pos=len(out)
        limit=min(k,128-pos,360-used-(128-pos)+1)
        stack=[]
        for j in range(limit):
            a=lower(p,token,a)
            token,conf=draft(p,a,tape[pos+j])
            stack.append((a,token))
            if adaptive and not conf: break
        used+=len(stack)
        for i,(state,guess) in enumerate(stack):
            b,true=tail(p,np.frombuffer(state.tobytes(),dtype=float),b,tape[pos+i])
            out.append(true)
            if true!=guess: break
        a,token=stack[i][0],true
        events.append((len(stack),i+1,guess,true))
    assert used<=360
    return bytes(out),a,b,events

# Latency in ns, full duplex, no jitter. Link flushes stale packets in order.
def sim(events,kind,cost,km,rate):
    a,b,c,d=cost
    prop=km*5000
    w=8000//rate
    local=255*a+127*b+128*c
    mac=255*6400+127*12800+128*20400
    if kind in ('local','copy','remote'):
        if kind=='remote':
            return [local+2*(prop+192*w)]*2+[1,384,0,1.]
        return [128*a+127*b+c,local,0,0,0,1.]
    # Prefix of 127, serialized one by one with backpressure
    link=a+704*w+126*max(a,704*w)
    server=a+704*w+prop+b+126*max(a,b,704*w)
    ready=link-704*w
    first=0; size=127*704; used=0
    for n,m,_,_ in events:
        used+=n
        if kind=='seq':
            link=max(ready+a,link)+704*w
            server=max(server,link+prop)+c
            ready=server+prop+65*w
            size+=769
        elif kind in ('stream','early'):
            start=max(ready+a+d,link)
            gap=max(a+d,705*w)
            link=start+705*w+(n-1)*gap
            server=max(server,start+705*w+prop)+c+(m-1)*max(c,gap)
            ack=server+prop+66*w
            ready=max(ready+n*(a+d),ack)
            size+=705*n+66
        else:
            link=max(ready+n*(a+d),link)+(64+641*n)*w
            server=max(server,link+prop)+m*c
            ready=server+prop+66*w
            size+=130+n*641
        if not first: first=ready
    ratio=1 if kind=='seq' else (127*19200+used*14000+128*20400)/mac
    assert ratio<=2 and size<=375680
    return [first,ready,len(events),size,used-128,ratio]

def metrics(rows):
    z=np.array(rows)
    return [round(float(v),6) for v in (np.median(z[:,0])/1e6,np.median(z[:,1])/1e6,
             np.percentile(z[:,1],95)/1e6,*z[:,2:].mean(0),max(z[:,3]),max(z[:,5]))]

cols='first50_ms end50_ms end95_ms rounds bytes discarded mac_ratio max_bytes max_mac'.split()
def main(stage):
    global cfg
    dev=stage=='dev'
    selected={} if dev else json.loads(Path('freeze.json').read_text())
    if dev: cfg={}
    modes=['gumbel'] if dev else ['gumbel','greedy']
    opt={f+str(k):(f,k) for f in classes for k in [2,4,8,16] if dev or k==selected[f]}
    opt.update({f:(f,1) for f in ['seq','local','copy','remote']})
    raw={(mode,name):[] for mode in modes for name in opt}
    trace=None; losses=[]
    s=verify(DATA.read_bytes())
    x=np.frombuffer(s[:120606 if dev else 142401].encode(),np.uint8).astype(int)-32
    for seed in seeds:
        p=saved(seed)
        assert hashlib.sha256(b''.join(w.tobytes() for w in p)).hexdigest()==log[str(seed)]['weights_sha256']
        if dev: cfg[str(seed)]=profile(p)
        else: losses.append(loss(p,x[120606:]))
        for j,start in enumerate(plan[stage]):
            ctx=x[start:start+128]
            for mode in modes:
                tape=np.random.default_rng([seed,j]).gumbel(size=(128,V)) if mode=='gumbel' else np.zeros((128,V))
                ref=generate(p,ctx,tape,False)
                cache={}
                for name,(kind,k) in opt.items():
                    if k==1:
                        if kind=='seq':
                            actual=generate(p,ctx,tape,True)
                            assert actual[0]==ref[0]
                        events=[(1,1,0,0)]*128
                    else:
                        key=k,kind in ('adapt','early')
                        if key not in cache: cache[key]=blocks(p,ctx,tape,*key)
                        out,a,b,events=cache[key]
                        assert out==ref[0] and np.array_equal(a,ref[1]) and np.array_equal(b,ref[2])
                        if not dev and trace is None and any(n>m for n,m,_,_ in events):
                            trace=[seed,j,mode,name,events]
                    raw[mode,name].append((seed,events))
    grid=list(product([0,200,1000,3000,6000,10000],[10,100,1000])) if dev else [(6000,100)]
    primary={}
    with open(stage+'.csv','w') as file:
        w=csv.writer(file,lineterminator='\n')
        w.writerow(['mode','name','km','Mbps']+cols)
        for (mode,name),runs in raw.items():
            for km,rate in grid:
                rows=[sim(e,opt[name][0],cfg[str(seed)],km,rate) for seed,e in runs]
                w.writerow([mode,name,km,rate]+metrics(rows))
                if (km,rate)==(6000,100): primary[mode,name]=np.array(rows)
    if dev:
        for f in classes:
            selected[f]=min([2,4,8,16],key=lambda k:(*metrics(primary['gumbel',f+str(k)])[2:3],metrics(primary['gumbel',f+str(k)])[4],k))
        Path('cost.json').write_text(json.dumps(cfg)+'\n')
        Path('freeze.json').write_text(json.dumps(selected)+'\n')
    else:
        Path('failure.json').write_text(json.dumps(trace)+'\n')
        idx=np.random.default_rng(771).integers(64,size=(2000,64))
        result={'test_nats':losses}
        for (mode,name),z in primary.items():
            a=z[:,1].reshape(3,64)
            b=primary[mode,'seq'][:,1].reshape(3,64)
            gain=1-np.percentile(a[:,idx],95,axis=(0,2))/np.percentile(b[:,idx],95,axis=(0,2))
            result[mode+'_'+name]=dict(seed_metrics=[metrics(u) for u in np.split(z,3)],
                paired_p95_saving_ci=np.quantile(gain,[.025,.975]).tolist())
        Path('detail.json').write_text(json.dumps(result,indent=1)+'\n')
    Path(stage+'.cpu').write_text(str(time.process_time())+'\n')
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('dev','test')
    main(sys.argv[1])
