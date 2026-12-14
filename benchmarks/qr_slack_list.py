"""Split the soft-evidence failures of qr_slack.py into no answer, wrong answer, and true-but-not-first.

    python benchmarks/qr_slack_list.py PHOTO

Same extra random flips as qr_slack.py, but decoded with `decode_list` (margin 40 evidence units, top 2
format words, 20 entries). A trial succeeds only when the true symbol is the first and only entry.
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qr_photo as qp  # noqa: E402
import qr_soft as qs  # noqa: E402

r = qp.read(Path(sys.argv[1]), 11); EV = r['ev']; lay=qs.LAYOUTS[11]; nb=lay.ncw*8
WANT=qs.decode_symbol(11,EV,top=4,native=3)[0]
def trial(a):
    x,seed=a
    rng=np.random.default_rng(seed)
    cells=rng.random(nb)<x
    flip=np.zeros(EV.shape,bool); flip[lay.rr[:nb][cells],lay.cc[:nb][cells]]=True
    ev=np.where(flip,-EV,EV)
    lst,capped=qs.decode_list(11,ev,top=2,order=3,margin=40.0,limit=20)
    if not lst: return 'none',0
    ranks=[i for i,f in enumerate(lst) if f[3]==WANT]
    if ranks==[0]: return ('ok-unique' if len(lst)==1 else 'ok-first-but-list>1'),len(lst)
    if ranks: return 'true-not-first',len(lst)
    return 'wrong-only',len(lst)
if __name__=='__main__':
    T=24
    with mp.Pool() as pool:
        for x in (0.01,0.015,0.02,0.03):
            res=pool.map(trial,[(x,s) for s in range(T)])
            from collections import Counter
            c=Counter(r[0] for r in res)
            print(f'{x:.1%}:',dict(c),flush=True)
