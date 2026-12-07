"""Decode the copies of one code in the uncovered photo, each at its own rotation, with no help from zxing-cpp.

    python benchmarks/border_copies.py PHOTO_UNCOVERED

For each crop: try the four quarter turns, straighten each (`dmrs.orient`), scan every position and module size
(16 or 18) with the native border scorer, keep the best, then decode at that place (max order 3, margin 10 nats).
The crop boxes were set by eye (three codes side by side, 2000-px-wide preview coordinates).
"""
import sys, time
import cv2, numpy as np
from dmrs import spec
from dmrs.border import border
from dmrs.borderscan import similarity
from dmrs.orient import dominant_angle, straighten
from dmrs.regret import decode, llr_of
from dmrs.sampling import Maps, soft_sampler
img=cv2.imread(sys.argv[1])
f=4080/2000
def txt(cw,nd): return "".join((chr(b-1) if 33<=b-1<=126 else ('[%02d]'%(b-130) if 130<=b<=229 else '·')) for b in cw[:nd])
for name,(x0,x1) in {"code 2":(100,580),"code 3":(580,1060),"code 4":(1060,1540)}.items():
    c0=img[int(570*f):int(1040*f),int(x0*f):int(x1*f)]
    c=cv2.resize(c0,None,fx=0.2,fy=0.2,interpolation=cv2.INTER_AREA)
    best=None
    for k,rot in enumerate((None,cv2.ROTATE_90_CLOCKWISE,cv2.ROTATE_180,cv2.ROTATE_90_COUNTERCLOCKWISE)):
        im=c if rot is None else cv2.rotate(c,rot)
        ang=dominant_angle(im); im=straighten(im,ang)
        maps=Maps(im,10.0); nat=maps.native(); h,w=im.shape[:2]
        xs,ys=np.meshgrid(np.arange(0,w,1.0),np.arange(0,h,1.0),indexing="ij"); xs,ys=xs.ravel(),ys.ravel()
        for size in (16,18):
            for pitch in np.arange(7.0,13.0,0.4):
                s=nat.scores_affine(similarity(xs,ys,pitch,0.0),size=size,left_bar=True,threads=8); i=int(np.argmax(s))
                if best is None or s[i]>best[0]: best=(s[i],k,size,pitch,xs[i],ys[i],ang,im,maps)
    s,k,size,pitch,x,y,ang,im,maps=best
    sp=spec(size); v=soft_sampler(im,pitch,size,maps=maps)(float(x),float(y),1.0)
    t=time.perf_counter(); m,_=decode(sp,llr_of(sp,v),3,10.0,1000,8)
    print(f"{name}: rotation {k*90} deg, size {size}, border score {s:.1f}, pitch {pitch:.1f}; decode list {len(m)} capped {m.capped}, {time.perf_counter()-t:.1f}s",flush=True)
    for i,cd in enumerate(m[:3]): print(f"   +{(cd.regret-m[0].regret)/2:.1f} nats  {txt(cd.codeword,sp.nd)}",flush=True)
