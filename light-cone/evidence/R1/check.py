"""Replay and integer-nanosecond calibration. Not a WAN benchmark."""
from model import *
import csv, resource

def tail(p,a,b,g):
    b=upper(p,a,b)
    return b,int(np.argmax(b@p[8]+p[9]+g))

def generate(p,context,tape,split):
    a=b=np.zeros(H)
    out=[]
    for i in range(255):
        x=context[i] if i<128 else out[-1]
        a=lower(p,x,a)
        if split:
            msg=a.astype('<f8',copy=False).tobytes()
            assert len(msg)==640
            remote=np.frombuffer(msg,'<f8')
            if i<127:
                b=upper(p,remote,b)
            else:
                b,s=tail(p,remote,b,tape[i-127])
                out.append(bytes([s])[0])
        else:
            b=np.tanh(a@p[3]+b@p[4]+p[5])
            if i>=127:
                out.append(int((b@p[8]+p[9]+tape[i-127]).argmax()))
    return bytes(out),a,b

def bench(f):
    for _ in range(200): f()
    a=[]
    for _ in range(51):
        t=time.perf_counter_ns()
        for _ in range(100): f()
        a.append((time.perf_counter_ns()-t)//100)
    return int(np.median(a))

def send(ready,free,n,prop=30000000,wire=80):
    end=max(ready,free)+(64+n)*wire
    return end,end+prop

def schedule(cost,prop=30000000,wire=80):
    A=F=B=R=C=0
    rows=[]
    for i in range(255):
        A=max(A,C)+cost[0]
        F,arr=send(A,F,640,prop,wire)
        B=max(B,arr)+cost[1+(i>=127)]
        if i>=127:
            R,C=send(B,R,1,prop,wire)
        rows.append([i,A,F,arr,B,R,C])
    return rows

def verify_clock(rows,cost,prop=30000000,wire=80):
    assert len(rows)==255
    a=f=b=r=c=0
    for t,(i,A,F,arr,B,R,C) in enumerate(rows):
        assert t==i and A==max(a,c)+cost[0]
        assert F==max(A,f)+704*wire and arr==F+prop
        assert B==max(b,arr)+cost[1+(t>=127)]
        if t<127:
            assert R==C==0
        else:
            assert R==max(r,B)+65*wire and C==R+prop
        a,f,b,r,c=A,F,B,R,C

def accept(version,expected,arrival,deadline):
    return version==expected and arrival<=deadline

def clock_tests():
    assert send(0,0,640)==(56320,30056320)
    assert send(30056320,0,1)[1]==60061520
    assert max(send(0,0,n)[1] for n in (640,1))==30056320
    assert send(4,56320,640)[1]==30112640
    assert not accept(1,2,2,4) and not accept(3,2,2,4)
    assert accept(2,2,4,4) and not accept(2,2,5,4)
    rows=schedule([0]*3,0,0)
    assert rows[-1][-1]==0
    assert schedule([0]*3,30000000,0)[-1][-1]==7680000000
    bad=schedule([2,3,4])
    bad[127][3]-=1
    try:
        verify_clock(bad,[2,3,4])
    except AssertionError:
        return 'rejected early arrival by 1 ns'
    raise ValueError('future leak')

def run():
    assert __debug__
    result={'test':clock_tests()}
    _,dev=data()
    for seed in seeds:
        p=saved(seed)
        h=np.ones(H)
        g=np.ones(V)
        cost=[bench(lambda:lower(p,4,h)),bench(lambda:upper(p,h,h)),
              bench(lambda:tail(p,h,h,g))]
        rows=schedule(cost)
        verify_clock(rows,cost)
        verify_clock(schedule(cost,0,0),cost,0,0)
        local=255*cost[0]+127*cost[1]+128*cost[2]
        stats=dict(ns=cost,first_ns=rows[127][-1],end_ns=rows[-1][-1],
                   local_ns=local,zero_net_ns=schedule(cost,0,0)[-1][-1],
                   params=[sum(z.size for z in p[:3]+p[6:8]),
                           sum(z.size for z in p[3:6]+p[8:])])
        for mode in ('gumbel','greedy'):
            sequences=[]
            for j in range(64):
                s=j*(len(dev)-128)//63
                ctx=dev[s:s+128]
                tape=np.random.default_rng([seed,j]).gumbel(size=(128,V)) if mode=='gumbel' else np.zeros((128,V))
                ref=generate(p,ctx,tape,False)
                got=generate(p,ctx,tape,True)
                assert got[0]==ref[0] and len(got[0])==128
                assert all(np.array_equal(x,y) for x,y in zip(ref[1:],got[1:]))
                sequences.append(got[0])
                if seed==17 and not j and mode=='gumbel':
                    with open('trace.csv','w',newline='') as f:
                        w=csv.writer(f,lineterminator='\n')
                        w.writerow(['step','A_done','tx_end','B_arrival','B_done','reply_end','A_confirm','output_id'])
                        for i,row in enumerate(rows):
                            w.writerow(row+['' if i<127 else got[0][i-127]])
            stats[mode]=dict(matched=len(sequences),unique=len(set(sequences)),
                             digest=hashlib.sha256(b''.join(sequences)).hexdigest())
        result[seed]=stats
    result['linux_maxrss_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['cpu_s']=time.process_time()
    Path('checks.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    run()
