# UA_Airfields_Library: blue rotating "wheel" trainer (the star tent is in make_small_outdoor.py)
import numpy as np, os
from library_paths import object_path, texture_path
def write(name,V,tex,extra=()):
    n=len(V); L=["I","800","OBJ","","TEXTURE\t"+tex,"POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]
    L+=["VT\t"+"\t".join("%.4f"%a for a in v) for v in V]+[""]+["IDX\t%d"%i for i in range(n)]+[""]+list(extra)+["TRIS\t0 %d"%n,""]
    open(object_path(name),'w').write("\n".join(L)); print(name,n//3)
def tube(V,p0,p1,r,uv,N=8):
    p0=np.array(p0,float);p1=np.array(p1,float); t=(p1-p0)/np.linalg.norm(p1-p0)
    ref=np.array([0,0,1.]) if abs(t[2])<0.9 else np.array([1.,0,0]); a=np.cross(t,ref); a/=np.linalg.norm(a); b=np.cross(t,a)
    u0,v0,u1,v1=uv
    for k in range(N):
        A0=2*np.pi*k/N; A1=2*np.pi*(k+1)/N; e0=a*np.cos(A0)+b*np.sin(A0); e1=a*np.cos(A1)+b*np.sin(A1)
        q=[p0+r*e0,p0+r*e1,p1+r*e1,p1+r*e0]; nn=[e0,e1,e1,e0]; uu=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
        for i in (0,2,1,0,3,2): V.append((*q[i],*nn[i],*uu[i]))
# ---- wheel trainer: two A-frames, axle at 1.55 m, double ring r=1.4 with crossbars and spokes
BLUE=(1/3+0.01,0.51,2/3-0.01,0.99)  # blue painted cell of textures/parachute_training.png
V=[]; Y=1.55; Rw=1.4; Xs=0.55; N=24
for x in (-0.95,0.95):
    tube(V,(x,0,-0.9),(x,Y+0.05,0),0.04,BLUE); tube(V,(x,0,0.9),(x,Y+0.05,0),0.04,BLUE); tube(V,(x,0.05,-0.9),(x,0.05,0.9),0.035,BLUE)
tube(V,(-1.0,Y,0),(1.0,Y,0),0.03,BLUE)
ring=lambda x:[np.array([x,Y+Rw*np.cos(2*np.pi*k/N),Rw*np.sin(2*np.pi*k/N)]) for k in range(N+1)]
for x in (-Xs,Xs):
    pts=ring(x)
    for a,b in zip(pts[:-1],pts[1:]): tube(V,a,b,0.025,BLUE,6)
    for k in range(0,N,4): tube(V,(x,Y,0),pts[k],0.015,BLUE,5)
for k in range(0,N,3):
    a=ring(-Xs)[k]; b=ring(Xs)[k]; tube(V,a,b,0.02,BLUE,6)
# foot plates and hand grips
tube(V,(-0.25,Y-Rw+0.02,-0.15),(-0.25,Y-Rw+0.02,0.15),0.02,BLUE,5); tube(V,(0.25,Y-Rw+0.02,-0.15),(0.25,Y-Rw+0.02,0.15),0.02,BLUE,5)
write('parachute_training/rotating_wheel_trainer.obj',V,'../../textures/parachute_training.png',["ATTR_LOD\t0\t800"])
