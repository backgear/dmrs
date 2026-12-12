"""How much extra damage can each repair take? Flip random codeword modules of a real photo's evidence.

    python benchmarks/qr_slack.py PHOTO [--version 11]

Evidence comes from qr_photo.read. Each trial negates the evidence of extra randomly chosen codeword
modules (confidently wrong, the harshest case) and asks three repairs to recover the symbol the
unflipped evidence decodes to: a byte decoder on thresholded modules, the native bit-level search on
thresholded modules, and the native search on the soft evidence. 24 trials per flip rate.
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qr_photo as qp  # noqa: E402
import qr_soft as qs  # noqa: E402

PHOTO = Path(sys.argv[1]) if len(sys.argv) > 1 else None
r = qp.read(PHOTO, 11) if PHOTO else None; EV = r['ev']; lay=qs.LAYOUTS[11]; ec,dl,idx=lay.plans['H']; nb=lay.ncw*8
best=qs.decode_symbol(11,EV,top=4,native=3); WANT=best[0]; MASK=best[2]

def byte_decoder(ev):
    raw=((ev[lay.rr,lay.cc]>0)^lay.masks[MASK])[:nb].reshape(-1,8)
    cws=[int("".join(map(str,row.astype(int))),2) for row in raw]
    data=[]
    for b in range(len(dl)):
        out=qs.rs_decode([cws[i] for i in idx[b]],ec,[])
        if out is None: return False
        data+=out[:dl[b]]
    return data==WANT

def byte_erasure_decoder(ev):
    """Byte decoder that is told which bytes hold a weak module (|evidence| < 0.25): they are erasures."""
    sel = (slice(None, nb),)
    raw = ((ev[lay.rr, lay.cc] > 0) ^ lay.masks[MASK])[:nb].reshape(-1, 8)
    weak = (np.abs(ev[lay.rr, lay.cc]) < 0.25)[:nb].reshape(-1, 8).any(axis=1)
    cws = [int("".join(map(str, row.astype(int))), 2) for row in raw]
    data = []
    for b in range(len(dl)):
        blk = [cws[i] for i in idx[b]]
        out = qs.rs_decode(blk, ec, [j for j, i in enumerate(idx[b]) if weak[i]])
        if out is None:
            return False
        data += out[:dl[b]]
    return data == WANT


def trial(a):
    x,seed=a
    rng=np.random.default_rng(seed)
    flip=np.zeros(EV.shape,bool)
    cells=rng.random(nb)<x
    flip[lay.rr[:nb][cells],lay.cc[:nb][cells]]=True
    ev=np.where(flip,-EV,EV)
    hard=np.where(ev>0,1.0,-1.0)
    s=qs.decode_symbol(11,ev,top=1,native=3)
    h=qs.decode_symbol(11,hard,top=1,native=3)
    return byte_decoder(ev), byte_erasure_decoder(ev), h is not None and h[0]==WANT, s is not None and s[0]==WANT, int(cells.sum())
if __name__=='__main__':
    T=24
    with mp.Pool() as pool:
        print('extra flips (share of 3232 codeword modules) | byte decoder | byte decoder + weak bytes as erasures | bit repair, hard decisions | bit repair, soft evidence',flush=True)
        for x in (0,0.005,0.01,0.015,0.02,0.03,0.04,0.06):
            res=pool.map(trial,[(x,s) for s in range(T)])
            print(f'{x:5.1%} (~{np.mean([r[4] for r in res]):.0f} modules) | {sum(r[0] for r in res)}/{T} | {sum(r[1] for r in res)}/{T} | {sum(r[2] for r in res)}/{T} | {sum(r[3] for r in res)}/{T}',flush=True)
