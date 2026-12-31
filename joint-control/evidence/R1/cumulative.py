"""Post-primary exploratory cumulative state cost, not a frozen endpoint."""
import time,json
from pathlib import Path
import numpy as np
t=time.process_time()
P=Path(__file__).resolve().parent
data=json.loads((P/'summary.json').read_text())
out=[]
for d in data['two_step']:
    n=d['n']
    single=next(x for x in data['one_step'] if x['n']==n)
    # Sum of individual lower bounds holds for every policy (even when each
    # optimum cannot be achieved by the same policy).
    c1=single['C']; c2=d['C_lower']; q2=d['quantum_first_then_greedy']
    # Construct a feasible classical mirror policy: first step maximizes
    # its mean norm; second locally greedily cancels the prior vector.
    a=2*np.pi*np.arange(n)/n
    u=np.stack((np.cos(a),np.sin(a)),axis=1)
    k=float(np.abs(u@u[0]).mean())
    m=2/(n*np.sin(np.pi/n))
    # first cost c1, final cost 4-4k -2*(1-k)^2*m^2.
    c2_policy=4-4*k-2*(1-k)**2*m*m
    # Also evaluate final-only optimized deterministic policy in cumulative objective
    first=u*np.where(u@np.array([np.cos(np.pi/n),np.sin(np.pi/n)])>=0,1,-1)[:,None]
    # orientation set halfway between settings; for n divisible by 4, no ties.
    assert abs(np.linalg.norm(first.mean(0))-m)<1e-12
    w=first@u.T
    # Independent random tie-breaking. Keep mean and second moment.
    sign=-np.sign(np.where(np.abs(w)<1e-12,0.,w))
    means=first[:,None,:]+sign[:,:,None]*u[None,:,:]
    second_moment=(2+2*sign*w).mean()
    c2_direct=2*(second_moment-np.sum(means.mean((0,1))**2))
    assert abs(c2_direct-c2_policy)<1e-12
    qcost=1+q2
    lb=c1+c2
    ub=c1+c2_policy
    assert ub>lb-1e-9
    upper_beta=(c1-1)/(q2-c2)
    row=dict(n=n,C_lower=lb,C_upper=ub,Q_witness=qcost,certified_gap=lb-qcost,
             beta_limit_from_separate_bounds=upper_beta,terminal_only_Q=q2,terminal_only_C_upper=d['C_upper'])
    out.append(row); print(row,flush=True)
print('CPU seconds',time.process_time()-t)
(P/'cumulative.json').write_text(json.dumps(dict(results=out,cpu_seconds=time.process_time()-t),indent=2)+'\n')
