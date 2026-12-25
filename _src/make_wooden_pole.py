import numpy as np, os
from PIL import Image, ImageFilter
from library_paths import object_path, texture_path
rng=np.random.default_rng(7)
W,H=128,1024
base=np.array([62,48,38],float)
n=rng.normal(0,1,(H//8,W//8)); n=(n-n.min())/np.ptp(n)
n=np.array(Image.fromarray((n*255).astype(np.uint8)).resize((W,H),Image.BICUBIC)).astype(float)/255
img=base[None,None,:]*(0.8+0.4*n[...,None])
for i in range(40):
    x=rng.integers(0,W-4); y0=rng.integers(0,H-80); L=rng.integers(40,300); w=rng.integers(1,4)
    col=np.array([110,60,30])*rng.uniform(0.7,1.1)
    seg=img[y0:y0+L,x:x+w]; a=np.linspace(0.6,0,seg.shape[0])[:,None,None]*rng.uniform(0.3,0.8)
    img[y0:y0+L,x:x+w]=seg*(1-a)+col*a
yy=np.linspace(0,1,H)[:,None,None]
img*=1-0.25*np.clip((yy-0.85)/0.15,0,1)
Image.fromarray(np.clip(img,0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)).save(texture_path('wooden_pole.png'))
HT=7.3; verts=[]
def ring(y,r,N): return [(r*np.cos(2*np.pi*k/N), y, r*np.sin(2*np.pi*k/N)) for k in range(N+1)]
def tube(y0,y1,r0,r1,v0,v1,N=8):
    a=ring(y0,r0,N); b=ring(y1,r1,N)
    for k in range(N):
        ang=2*np.pi*(k+0.5)/N; nn=(np.cos(ang),0,np.sin(ang))
        p=[(a[k],k/N,v0),(a[k+1],(k+1)/N,v0),(b[k+1],(k+1)/N,v1),(b[k],k/N,v1)]
        for i in (0,2,1,0,3,2):
            (x,y,z),u,v=p[i]; verts.append((x,y,z,*nn,u,v))
def cap(y,r,up,N=8):
    c=ring(y,r,N)
    for k in range(N):
        tri=[(0,y,0),c[k+1],c[k]] if up else [(0,y,0),c[k],c[k+1]]
        for (x,yy,z) in tri: verts.append((x,yy,z,0,1 if up else -1,0,0.5,0.98))
rb,rt=0.12,0.075; r=lambda y: rb+(rt-rb)*y/HT
tube(0,HT,rb,rt,0,1)
for yc in (2.5,4.9):
    rr=r(yc)+0.02; tube(yc,yc+0.08,rr,rr,yc/HT,(yc+0.08)/HT); cap(yc+0.08,rr,True); cap(yc,rr,False)
cap(HT,rt,True)
tube(HT,HT+0.5,0.012,0.008,0.95,1.0,N=6)
n=len(verts)
L=["I","800","OBJ","","TEXTURE\t../../textures/wooden_pole.png","POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]
L+=["VT\t"+"\t".join("%.4f"%a for a in v) for v in verts]+[""]
for i in range(0,n,10):
    c=list(range(i,min(i+10,n)))
    L.append("IDX10\t"+"\t".join(map(str,c)) if len(c)==10 else "\n".join("IDX\t%d"%k for k in c))
L+=["","ATTR_LOD\t0\t2000","TRIS\t0 %d"%n,""]
open(object_path('masts/wooden_pole_8m.obj'),'w').write("\n".join(L))
print(n)
