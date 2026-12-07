"""Pick the place with a judged-module rule or a gray penalty, with and without a start prior. Two phone photos.

    python benchmarks/border_gate.py PHOTO_RX PHOTO_TAPE

Candidates are the best native-scored places (top 400 per module size, 6,000 overall); each is re-read with the
Python scorer to count its gray and wrong border modules. Rules: plain score; a minimum fraction of border modules
judged (not gray); score minus a penalty per gray module. "Reach" limits the center to that many modules of the place
read off the photo by hand and the module size to within 10%, as `search` does with its start guess. FOUND: the
chosen center is within 0.8 module of the hand-placed one. The margin is over places a module away *within that
window*, so it depends on the window.
"""
import sys

import cv2
import numpy as np

from border_refine import CASES, Maps, border, crop, similarity
from dmrs.borderscan import BorderScan
from dmrs.orient import straighten

from dmrs.borderscan import BorderScan
TRUE={"tape":(91.6,89.8),"rx":(111,108)}
def collect(name,deg,size,pitches,K=400,win=None,**kw):
    c=CASES[name]; img=straighten(crop(sys.argv[1] if name=="rx" else sys.argv[2],c),deg)
    maps=Maps(img,c["maps"],**kw); nat=maps.native(); h,w=img.shape[:2]
    xs,ys=np.meshgrid(np.arange(-10,w+10,1.0),np.arange(-10,h+10,1.0),indexing="ij"); xs,ys=xs.ravel(),ys.ravel()
    if win:
        m=(np.abs(xs-win[0])<=win[2])&(np.abs(ys-win[1])<=win[2]); xs,ys=xs[m],ys[m]
    scan=BorderScan(img,c["maps"],size,maps=maps); edge=border(size); cand=[]
    for pitch in pitches:
        A=similarity(xs,ys,pitch,0.0); s=nat.scores_affine(A,size=size,left_bar=True,threads=8)
        for i in np.argsort(s)[-K:]:
            cand.append((s[i],pitch,xs[i],ys[i]))
    cand.sort(reverse=True); cand=cand[:6000]
    A=np.stack([similarity(x,y,p,0.0)[0] for _,p,x,y in cand])
    e=scan.samples_affine(A); gray=(e==0).sum(1); wrong=(((e<0)!=edge.black)&(e!=0)).sum(1)
    sc=np.array([t[0] for t in cand]); pos=np.array([[t[2],t[3]] for t in cand]); pit=np.array([t[1] for t in cand])
    return sc,gray,wrong,pos,pit,len(edge)
def pick(sc,gray,wrong,pos,pit,n,rule,tx):
    adj=rule(sc,gray,n); i=int(np.argmax(adj))
    far=np.hypot(pos[:,0]-pos[i,0],pos[:,1]-pos[i,1])>=pit[i]
    margin=adj[i]-adj[far].max()
    ok=np.hypot(pos[i,0]-tx[0],pos[i,1]-tx[1])<0.8*pit[i]
    return ok,adj[i],margin,gray[i],wrong[i],pos[i],pit[i]
RULES=[("plain score",lambda s,g,n:s),("min judged 70%",lambda s,g,n:np.where(n-g>=0.7*n,s,-1e9)),("min judged 85%",lambda s,g,n:np.where(n-g>=0.85*n,s,-1e9)),
 ("score - 0.25*gray",lambda s,g,n:s-0.25*g),("score - 0.5*gray",lambda s,g,n:s-0.5*g),("score - 1.0*gray",lambda s,g,n:s-1.0*g)]
for reach in (1.0,2.0):
  for cfg,kw in (("default",{}),("span 9, sat 130",dict(white_span=9,sat_max=130))):
    for name,deg,pitches in (("tape",-2.3,np.arange(7.6,9.5,0.2)),("rx",-2.7,np.arange(9.0,10.3,0.2))):
        t=TRUE[name]; pp=9.6 if name=="rx" else 8.5
        d=collect(name,deg,18,pitches,win=(t[0],t[1],reach*pp),**kw)
        for lab,rule in RULES:
            ok,adj,m,g,wr,pos,pit=pick(*d,rule,t)
            print(f"reach {reach:.0f} module, pitch within +-10%: {cfg:16} {name:4} {lab:18} -> {'FOUND' if ok else 'wrong'}  adj {adj:7.1f} margin {m:5.1f} gray {g:2d} wrong {wr} at ({pos[0]:.0f},{pos[1]:.0f}) pitch {pit:.1f}",flush=True)
