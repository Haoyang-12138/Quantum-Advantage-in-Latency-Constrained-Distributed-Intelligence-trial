"""R6. Cross-check all 81 catalogue rows and causal covers, standard library."""
import csv
from itertools import product
from pathlib import Path
from fractions import Fraction as F
from math import lcm
from collections import Counter
from review import pay, B, H, Z


def route(server,stay):
    return (server,server if stay else 1-server)


def rowkey(times):
    scale=lcm(*(v.denominator for v in times))
    M=pay(*(int(v*scale) for v in times))
    return bytes(M[x,y,route(0,i),route(z,j)] for x,y in Z for i,j,z in product(B,repeat=3))


def cover(key,restricted):
    # Sign alignment as a system of parity constraints on an eight-vertex graph.
    raw=[key[j:j+8] for j in range(0,128,8)]
    upper=[[max(row[j:j+2]) for j in (0,2,4,6)] for row in raw]
    adj=[[] for i in range(8)]
    for t,(a,b,c,d) in enumerate(upper):
        delta=a-b-c+d
        if not delta:
            continue
        if restricted and delta<0:
            return False
        i,j=t//4,t%4+4
        adj[i].append((j,delta<0))
        adj[j].append((i,delta<0))
    color={}
    for v in range(8):
        if v in color:
            continue
        color[v]=0
        stack=[v]
        while stack:
            i=stack.pop()
            for j,opposite in adj[i]:
                target=color[i]^opposite
                if j in color and target!=color[j]:
                    return False
                if j not in color:
                    color[j]=target
                    stack.append(j)
    # Bitset intersection keeps the SAME plan for all 16 path pairs.
    def plans(start):
        for first in ([start] if restricted else H):
            for leaf in product(B,repeat=4):
                yield tuple((first[x//2],leaf[x]) for x in range(4))
    C=[(a,b) for a in plans((0,0)) for b in plans((1,1))]
    admissible=[]
    for t,row in enumerate(raw):
        x,y=divmod(t,4)
        scores=[row[4*int(a[x][0]==a[x][1])+2*int(b[y][0]==b[y][1])+
                    (a[x][0]^b[y][0])] for a,b in C]
        admissible.append({v:sum(1<<i for i,s in enumerate(scores) if s>=v)
                           for v in set(upper[t])})
    for vector in product(B,repeat=8):
        allowed=(1<<len(C))-1
        for t,row in enumerate(upper):
            allowed &= admissible[t][row[2*vector[t//4]+vector[4+t%4]]]
        if not allowed:
            return False
    return True


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use assertions')
    data=Path(__file__).resolve().parents[1]/'r5'/'classes.csv'
    tables={}
    counts=Counter()
    for row in csv.DictReader(data.read_text().splitlines()):
        key=rowkey([F(row[k]) for k in 'SLGD'])
        assert key not in tables
        tables[key]=int(row['id'])
        status='R4' if cover(key,True) else 'extended' if cover(key,False) else 'open_by_cover'
        assert row['status']==status,(row,status)
        counts[status]+=1
    print('distinct rows',len(tables),'statuses',dict(counts))
    for g in [1,6,7,8,20,50,88,89,90,95,96,97,100,150,200]:
        print(g, [tables[rowkey((99,290,g,d))] for d in (300,290)])
    for times,expected in [((100,300,50,300),66),((99,290,50,300),66),
                           ((99,290,50,290),66),((100,300,100,300),67),
                           ((80,290,50,300),78)]:
        assert tables[rowkey(times)]==expected
        print(times,'class',expected)
