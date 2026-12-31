from model import *
import csv

tr,dev=data()
tab=np.bincount(tr[:-1]*V+tr[1:],minlength=V**2).reshape(V,V)+1
scores=[]
trainlog=json.loads(Path('training.json').read_text())
check=json.loads(Path('checks.json').read_text())
controls={}
for seed in seeds:
    p=saved(seed)
    assert hashlib.sha256(b''.join(w.tobytes() for w in p)).hexdigest()==trainlog[str(seed)]['weights_sha256']
    delta=[]
    for j in range(64):
        s=j*(len(dev)-128)//63
        x=dev[s:s+128]
        big=-np.log(tab[x[:-1],x[1:]]/tab.sum(1)[x[:-1]]).mean()
        delta.append(big-loss(p,x))
    scores.append(delta)
    values=check[str(seed)]
    a,b,c=values['ns']
    first=a+128*56320+30000000+c+30005200
    assert max(a,b)<56320 and values['first_ns']==first
    assert first+127*(a+30056320+c+30005200)==values['end_ns']
    local=255*a+127*b+128*c
    assert local==values['local_ns']
    controls[seed]={'A_or_copy_ns':local,'B_wait_batch_ns':local+2*(30000000+192*80)}
with open('trace.csv') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==255
ids=bytes(int(r['output_id']) for r in rows[127:])
assert len(ids)==128 and int(rows[-1]['A_confirm'])==check['17']['end_ns']
score=np.mean(scores,axis=0)
idx=np.random.default_rng(771).integers(64,size=(2000,64))
out={'nats_gap_by_seed':np.mean(scores,axis=1).tolist(),
     'mean':float(score.mean()),'ci95':np.quantile(score[idx].mean(1),[.025,.975]).tolist(),
     'deployment':controls,'wire_bytes':255*704+128*65,
     'cpu_s':time.process_time()}
Path('audit.json').write_text(json.dumps(out,indent=2)+'\n')
