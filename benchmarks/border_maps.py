"""Maps settings against two phone photos: black-block rejection, the tape photo's best place, the label's margin.

    python benchmarks/border_maps.py PHOTO_RX PHOTO_TAPE

For each Maps setting (color limit `sat_max`, white-estimate box `white_span`): how many modules of a solid black
square (4, 5, 6 and 8 modules wide, 10 px each) read as zero evidence; the tape photo's best 18x18 place after
straightening (score, margin over the next place a module away, border agree/gray/wrong) and the score at the place
read off the photo by hand; and the same best place for the label.
"""
import sys

import cv2
import numpy as np

from border_refine import CASES, Maps, border, climb, crop, score, similarity
from dmrs.orient import straighten

def blocks(**kw):
    out=[]
    for w in (4,5,6,8):
        m=10; img=np.full((30*m,30*m,3),235,np.uint8); a=10*m; img[a:a+w*m,a:a+w*m]=30
        mp=Maps(cv2.GaussianBlur(img,(0,0),0.8),10.0,**kw)
        out.append(sum(int(mp.read(np.array([[int(a+(k+.5)*m)]]),np.array([[a+w*m//2]]),10.0)[0,0]==0) for k in range(w)))
    return out
def scan(name,straight_deg,size,pitches,**kw):
    c=CASES[name]; img=straighten(crop(sys.argv[1] if name=="rx" else sys.argv[2],c),straight_deg)
    maps=Maps(img,c["maps"],**kw); nat=maps.native(); h,w=img.shape[:2]
    xs,ys=np.meshgrid(np.arange(-10,w+10,1.0),np.arange(-10,h+10,1.0),indexing="ij"); xs,ys=xs.ravel(),ys.ravel()
    rows=[]
    for pitch in pitches:
        s=nat.scores_affine(similarity(xs,ys,pitch,0.0),size=size,left_bar=True,threads=8); i=int(np.argmax(s)); rows.append((s[i],pitch,xs[i],ys[i]))
    rows.sort(reverse=True); r=rows[0]; far=[q for q in rows if np.hypot(q[2]-r[2],q[3]-r[3])>=r[1]]
    edge=border(size); P=np.array([r[1],0,r[2],0,r[1],r[3],0,0]); _,e=score(maps,edge,size,P[None],c["maps"]); e=e[0]
    k=np.where(e==0,"gray",np.where((e<0)==edge.black,"ok","wrong"))
    best=None
    if name=="tape":
        rng=np.random.default_rng(2)
        for pitch in np.arange(8.0,9.4,0.2):
          for cx in np.arange(88,96,1.0):
            for cy in np.arange(85,95,1.0):
              P=np.array([pitch,0,cx,0,pitch,cy,0,0]); s0,_=score(maps,edge,size,P[None],c["maps"])
              if best is None or s0[0]>best[0]: best=(s0[0],P)
        t,_=climb(maps,edge,size,best[1],c["maps"],best[1][0],rng,free=(True,)*6+(False,False)); best=t
    return r,far[0][0],k,best
CONF=[("default",{}),("sat 110",dict(sat_max=110)),("sat 130",dict(sat_max=130)),("span 5",dict(white_span=5)),("span 7",dict(white_span=7)),("span 5, sat 110",dict(white_span=5,sat_max=110)),("span 7, sat 110",dict(white_span=7,sat_max=110)),("span 7, sat 130",dict(white_span=7,sat_max=130)),("span 9, sat 130",dict(white_span=9,sat_max=130)),("chroma 28",dict(chroma_max=28.0)),("span 9, chroma 28",dict(white_span=9,chroma_max=28.0))]
for lab,kw in CONF:
    b=blocks(**kw)
    r,nxt,k,t=scan("tape",-2.3,18,np.arange(5,12,0.4),**kw)
    rr,nn,kk,_=scan("rx",-2.7,18,np.arange(8,13,0.4),**kw)
    print(f"{lab:16} black blocks 4/5/6/8 wide: zero modules {b} | tape: best {r[0]:.1f} margin {r[0]-nxt:.1f} ({(k=='ok').sum()}/{(k=='gray').sum()}/{(k=='wrong').sum()}) at ({r[2]:.0f},{r[3]:.0f}) pitch {r[1]:.1f}, hand-placed true place {t:.1f} | rx: {rr[0]:.1f} margin {rr[0]-nn:.1f} ({(kk=='ok').sum()}/{(kk=='gray').sum()}/{(kk=='wrong').sum()})",flush=True)
