import numpy as np, os
from PIL import Image
rng=np.random.default_rng(4)
S=256; img=np.zeros((S,S,4),np.uint8)
base=np.array([150,150,145]); 
for y in range(S):
    for x in range(S):
        gx=(x%32)<6 or (x%32)>27; gy=(y%16)<4
        if gx or gy or (x%32 in range(14,18)):
            c=base*rng.uniform(0.75,1.05); 
            if rng.random()<0.08: c=np.array([120,80,50])*rng.uniform(0.8,1.1)
            img[y,x,:3]=np.clip(c,0,255); img[y,x,3]=255
from library_paths import object_path, texture_path
Image.fromarray(img).save(texture_path('tiedown_mat.png'))
L,W,H=1.6,1.0,0.03
q=[(-L/2,H,-W/2,0,1),(L/2,H,-W/2,4,1),(L/2,H,W/2,4,0),(-L/2,H,W/2,0,0)]
V=[(*q[i][:3],0,1,0,*q[i][3:]) for i in (0,2,1,0,3,2)]
for x0,z0,x1,z1,n in ((-L/2,-W/2,L/2,-W/2,(0,0,-1)),(L/2,W/2,-L/2,W/2,(0,0,1)),(-L/2,W/2,-L/2,-W/2,(-1,0,0)),(L/2,-W/2,L/2,W/2,(1,0,0))):
    p=[(x0,0,z0,0,0),(x1,0,z1,1,0),(x1,H,z1,1,0.1),(x0,H,z0,0,0.1)]
    V+=[(*p[i][:3],*n,*p[i][3:]) for i in (0,2,1,0,3,2)]
n=len(V)
T=["I","800","OBJ","","TEXTURE\t../../textures/tiedown_mat.png","POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]+["VT\t"+"\t".join('%g'%a for a in v) for v in V]+[""]+["IDX\t%d"%i for i in range(n)]+["","ATTR_LOD\t0\t400","ATTR_no_blend\t0.5","TRIS\t0 %d"%n,""]
open(object_path('apron/tiedown_mat.obj'),'w').write("\n".join(T))
