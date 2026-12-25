# UA_Airfields_Library: parachute training props (procedural geometry + weathered atlas)
import numpy as np, os
from PIL import Image, ImageFilter
from library_paths import object_path, texture_path
rng=np.random.default_rng(11)
TS=1024; CW,CH=TS//3,TS//2          # 3x2 atlas cells
def noise(h,w,sc,oct=4):
    acc=np.zeros((h,w))
    for o in range(oct):
        s=max(2,int(sc/(2**o)))
        n=rng.normal(0,1,(h//s+2,w//s+2))
        acc+=np.array(Image.fromarray(n.astype(np.float32),'F').resize((w,h),Image.BICUBIC))/(2**o)
    return (acc-acc.min())/np.ptp(acc)
def paint(col,rustcol=(105,62,38),peel=0.62,streaks=50,grime=0.35):
    h,w=CH,CW; img=np.ones((h,w,3))*np.array(col,float)
    n=noise(h,w,40); img*=(0.9+0.2*n[...,None])
    # peeled patches -> rust / dark metal
    m=noise(h,w,25,5); mask=np.clip((m-peel)/0.06,0,1)[...,None]
    metal=np.array(rustcol,float)*(0.7+0.5*noise(h,w,8)[...,None])
    img=img*(1-mask)+metal*mask
    # rust streaks running down from peel spots
    for i in range(streaks):
        x=rng.integers(0,w-3); y0=rng.integers(0,h-40); L=rng.integers(20,160); ww=rng.integers(1,3)
        a=np.linspace(0.55,0,min(L,h-y0))[:,None,None]*rng.uniform(0.3,0.8)
        img[h-y0-len(a):h-y0][::-1][:, x:x+ww]=img[h-y0-len(a):h-y0][::-1][:, x:x+ww]*(1-a)+np.array(rustcol)*a
    # grime toward ground (image bottom = v0 = ground)
    g=np.clip(np.linspace(-0.6,1,h),0,1)[:,None,None]**2*grime
    img=img*(1-g)+np.array([60,55,45])*g
    return img
def planks(col,seams=4,worn=True):
    h,w=CH,CW; img=np.ones((h,w,3))*np.array(col,float)
    gr=noise(h,w,6,3); streak=np.array(Image.fromarray((rng.normal(0,1,(h,w//30))).astype(np.float32),'F').resize((w,h),Image.BICUBIC))
    img*=(0.85+0.15*gr[...,None]+0.08*streak[...,None])
    for k in range(1,seams):
        x=int(k*w/seams); img[:,x-2:x+2]*=0.45
    if worn:
        m=noise(h,w,20,4); mask=np.clip((m-0.55)/0.1,0,1)[...,None]
        img=img*(1-mask)+np.array([125,100,70])*(0.8+0.3*gr[...,None])*mask
    d=noise(h,w,30); img*=(0.85+0.15*d[...,None])
    return img
def concrete():
    h,w=CH,CW; n=noise(h,w,10,5); img=np.ones((h,w,3))*np.array([150,148,140.])*(0.75+0.35*n[...,None])
    m=noise(h,w,30); img*=1-0.25*np.clip((m-0.6)/0.2,0,1)[...,None]; return img
def strap():
    h,w=CH,CW; n=noise(h,w,6); return np.ones((h,w,3))*np.array([70,72,60.])*(0.8+0.4*n[...,None])
cells=[paint((212,214,210)),paint((60,110,170),peel=0.66),planks((115,138,150)),
       planks((112,86,58),seams=5,worn=False),concrete(),strap()]
tex=np.zeros((TS,TS,3))
names=['white','blue','board','wood','concrete','strap']
UV={}
for i,(nm,c) in enumerate(zip(names,cells)):
    cx,cy=i%3,i//3            # cy=0 -> top row of image
    tex[cy*CH:(cy+1)*CH, cx*CW:(cx+1)*CW]=c
    m=0.004
    UV[nm]=(cx*CW/TS+m, 1-(cy+1)*CH/TS+m, (cx+1)*CW/TS-m, 1-cy*CH/TS-m)
Image.fromarray(np.clip(tex,0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4)).save(texture_path('parachute_training.png'))

HREF=3.0   # world height that maps to the full v range of a paint cell (grime at the bottom)
def vmap(mat,y):
    u0,v0,u1,v1=UV[mat]; return v0+(v1-v0)*min(max(y/HREF,0),1)
def tube(V,p0,p1,r,mat,N=8):
    p0=np.array(p0,float);p1=np.array(p1,float); d=p1-p0; L=np.linalg.norm(d); t=d/L
    ref=np.array([0,0,1.]) if abs(t[2])<0.9 else np.array([1.,0,0]); a=np.cross(t,ref); a/=np.linalg.norm(a); b=np.cross(t,a)
    u0,v0,u1,v1=UV[mat]
    for k in range(N):
        A0=2*np.pi*k/N; A1=2*np.pi*(k+1)/N
        e0=a*np.cos(A0)+b*np.sin(A0); e1=a*np.cos(A1)+b*np.sin(A1)
        q=[p0+r*e0,p0+r*e1,p1+r*e1,p1+r*e0]; nn=[e0,e1,e1,e0]
        uu=[u0+(u1-u0)*k/N,u0+(u1-u0)*(k+1)/N]*2; uu=[uu[0],uu[1],uu[1],uu[0]]
        for i in (0,2,1,0,3,2): V.append((*q[i],*nn[i],uu[i],vmap(mat,q[i][1])))
def box(V,c0,c1,mat,planar=False):
    (x0,y0,z0),(x1,y1,z1)=c0,c1; u0,v0,u1,v1=UV[mat]
    F=[((1,0,0),[(x1,y0,z0),(x1,y0,z1),(x1,y1,z1),(x1,y1,z0)]),((-1,0,0),[(x0,y0,z1),(x0,y0,z0),(x0,y1,z0),(x0,y1,z1)]),
       ((0,1,0),[(x0,y1,z0),(x1,y1,z0),(x1,y1,z1),(x0,y1,z1)]),((0,-1,0),[(x0,y0,z1),(x1,y0,z1),(x1,y0,z0),(x0,y0,z0)]),
       ((0,0,1),[(x1,y0,z1),(x0,y0,z1),(x0,y1,z1),(x1,y1,z1)]),((0,0,-1),[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)])]
    for n,q in F:
        if planar and n[1]!=0:   # top/bottom: planks run along x, seams across z
            uv=[(u0+(u1-u0)*(p[2]-z0)/max(z1-z0,1e-6), v0+(v1-v0)*(p[0]-x0)/max(x1-x0,1e-6)) for p in q]
        else:
            uv=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
        for i in (0,1,2,0,2,3): V.append((*q[i],*n,*uv[i]))
def write(name,V,lod=800):
    n=len(V); L=["I","800","OBJ","","TEXTURE\t../../textures/parachute_training.png","POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]
    L+=["VT\t"+"\t".join("%.4f"%a for a in v) for v in V]+[""]
    for i in range(0,n,10):
        c=list(range(i,min(i+10,n))); L.append("IDX10\t"+"\t".join(map(str,c)) if len(c)==10 else "\n".join("IDX\t%d"%k for k in c))
    L+=["","ATTR_LOD\t0\t%d"%lod,"TRIS\t0 %d"%n,""]
    open(object_path(name),'w').write("\n".join(L)); print(name,n//3,'tris')
R=0.024   # tube radius (~48 mm pipe)

# --- 23v: stepped jump trainer
V=[]; W=0.55; xs=[0.0,1.1,2.1,3.1]; hs=[0.9,1.4,1.9]; ph=[0.9,1.4,1.9,2.5]
for x,h in zip(xs,ph):
    for z in (0.03,W-0.03): tube(V,(x,0,z),(x,h,z),R,'white')
for i,h in enumerate(hs):
    x0,x1=xs[i]-0.03,xs[i+1]+0.03
    box(V,(x0,h,0.0),(x1,h+0.04,W),'board',planar=True)
    for z in (0.03,W-0.03): tube(V,(xs[i],h-0.03,z),(xs[i+1],h-0.03,z),0.02,'white')
tube(V,(xs[3],2.5,0.03),(xs[3],2.5,W-0.03),R,'white')
for z in (0.05,W-0.05): tube(V,(-0.85,0.02,z),(0.0,0.9,z),0.025,'blue')
for x,y in ((-0.6,0.3),(-0.3,0.6)): box(V,(x-0.12,y-0.03,0.05),(x+0.12,y+0.01,W-0.05),'blue')
box(V,(-1.1,0,0.05),(-0.75,0.15,W-0.05),'wood',planar=True)
V=[(x-1.0,y,z-W/2,*r) for (x,y,z,*r) in V]
# landing_practice_steps.obj is written by make_workshop_gear.py

# --- 23a: pedestal with An-2 door frame on the long edge, at the end opposite the step
V=[]; L_,Wt,H=1.9,0.75,0.55
for x in (0.04,L_-0.04):
    for z in (0.04,Wt-0.04): tube(V,(x,0,z),(x,H,z),R,'white')
box(V,(0,H,0),(L_,H+0.05,Wt),'wood',planar=True)
for z in (0.02,Wt-0.02): tube(V,(0,H-0.03,z),(L_,H-0.03,z),0.02,'white')
y0=H+0.05; dh=1.45; rr=0.22; zd=Wt-0.025; dx1=L_-0.03; dx0=dx1-0.8
pts=[(dx0,y0)]+[(dx0,y0+dh-rr)]
for k in range(1,7):
    a=np.pi-np.pi/2*k/6; pts.append((dx0+rr+rr*np.cos(a), y0+dh-rr+rr*np.sin(a)))
for k in range(0,7):
    a=np.pi/2-np.pi/2*k/6; pts.append((dx1-rr+rr*np.cos(a), y0+dh-rr+rr*np.sin(a)))
pts.append((dx1,y0)); pts.append((dx0,y0))
for (xa,ya),(xb,yb) in zip(pts[:-1],pts[1:]): tube(V,(xa,ya,zd),(xb,yb,zd),0.022,'white',N=6)
box(V,(-0.55,0,0.1),(-0.05,0.22,Wt-0.1),'wood',planar=True)
V=[(x-L_/2,y,z-Wt/2,*r) for (x,y,z,*r) in V]
write('parachute_training/exit_platform.obj',V)

# --- 23b: big П-frame (plain pipe, sharp corners) with two parachute suspension harnesses
V=[]; Wf=5.0; Hf=3.0; R2=0.055
for x in (0.0,Wf):
    box(V,(x-0.22,0,-0.22),(x+0.22,0.08,0.22),'concrete')
    tube(V,(x,0,0),(x,Hf+R2,0),R2,'white',N=10)
tube(V,(-R2,Hf,0),(Wf+R2,Hf,0),R2,'white',N=10)
def strap_line(p0,p1,r=0.012): tube(V,p0,p1,r,'strap',N=5)
def ring(c,rx,ry,r=0.014,n=12):
    P=[(c[0]+rx*np.cos(2*np.pi*k/n),c[1],c[2]+ry*np.sin(2*np.pi*k/n)) for k in range(n+1)]
    for p,q in zip(P[:-1],P[1:]): strap_line(p,q,r)
def harness(xc,drop=0.0):
    box(V,(xc-0.05,Hf-0.16,-0.04),(xc+0.05,Hf-0.05,0.04),'strap')
    yb=Hf-0.65-drop
    strap_line((xc,Hf-0.16,0),(xc,yb,0),0.01)
    tube(V,(xc-0.22,yb,0),(xc+0.22,yb,0),0.015,'blue',N=6)
    y1=yb-0.75; y2=y1-0.3; y3=y2-0.3; y4=y3-0.25
    for sx in (-0.2,0.2): strap_line((xc+sx,yb,0),(xc+sx*0.9,y1,0))
    for sx in (-0.17,0.17):
        strap_line((xc+sx*1.05,y1,0),(xc+sx,y2,0.08)); strap_line((xc+sx*1.05,y1,0),(xc+sx,y2,-0.08))
        strap_line((xc+sx,y2,0.08),(xc+sx,y3,0.11)); strap_line((xc+sx,y2,-0.08),(xc+sx,y3,-0.11))
    strap_line((xc-0.17,y2,0.08),(xc+0.17,y2,0.08))
    ring((xc,y3,0),0.19,0.12)
    for sx in (-0.1,0.1):
        ring((xc+sx,y4,0.02),0.08,0.085)
        strap_line((xc+sx*1.4,y3,0.1),(xc+sx,y4+0.06,0.09)); strap_line((xc+sx*1.4,y3,-0.1),(xc+sx,y4+0.06,-0.06))
    box(V,(xc-0.06,y2-0.05,0.07),(xc+0.06,y2+0.05,0.1),'blue')
harness(Wf/3); harness(2*Wf/3,0.15)
V=[(x-Wf/2,y,z,*r) for (x,y,z,*r) in V]
write('parachute_training/harness_frame_double.obj',V,lod=1000)

# --- garden swing bench with canopy (гойдалка-диван з навісом)
V=[]; Ls=2.0; Hs=1.95; Ds=1.3
for x in (0.0,Ls):
    tube(V,(x,0,-Ds/2),(x,Hs,0),0.025,'strap'); tube(V,(x,0,Ds/2),(x,Hs,0),0.025,'strap')
    tube(V,(x,0.05,-Ds/2),(x,0.05,Ds/2),0.02,'strap')
tube(V,(-0.03,Hs,0),(Ls+0.03,Hs,0),0.03,'strap')
# canopy (two sloped fabric panels + valance)
ch=Hs+0.12
for sz in (-1,1):
    p=[(-0.08,ch+0.1,0),(Ls+0.08,ch+0.1,0),(Ls+0.08,ch-0.12,sz*0.75),(-0.08,ch-0.12,sz*0.75)]
    n=np.array([0,0.75,sz*0.22]); n/=np.linalg.norm(n); u0,v0,u1,v1=UV['strap']
    uv=[(u0,v1),(u1,v1),(u1,v0),(u0,v0)]
    order=(0,1,2,0,2,3) if sz>0 else (0,2,1,0,3,2)
    for i in order: V.append((*p[i],*n,*uv[i]))
    for i in (order[2],order[1],order[0],order[5],order[4],order[3]): V.append((*p[i],*(-n),*uv[i]))
    box(V,(-0.08,ch-0.3,sz*0.75-0.01),(Ls+0.08,ch-0.12,sz*0.75+0.01),'strap')
# seat on two suspension rods
sx0,sx1=0.2,Ls-0.2; sy=0.5
for x in (sx0+0.05,sx1-0.05):
    tube(V,(x,Hs,0),(x,sy+0.55,-0.25),0.008,'strap',N=4); tube(V,(x,Hs,0),(x,sy,0.2),0.008,'strap',N=4)
box(V,(sx0,sy,-0.25),(sx1,sy+0.1,0.25),'board')          # cushion
box(V,(sx0,sy+0.1,-0.3),(sx1,sy+0.6,-0.22),'board')      # backrest
for x in (sx0,sx1): box(V,(x-0.03,sy,-0.25),(x+0.03,sy+0.3,0.25),'strap')  # armrests
V=[(x-Ls/2,y,z,*r) for (x,y,z,*r) in V]
write('recreation/swing_bench_canopy.obj',V)

# --- white pipe fence segment, 3 m (posts at both ends; place end-to-end)
V=[]; Lf=3.0; Hp=1.1
for x in (0.0,Lf): tube(V,(x,0,0),(x,Hp+0.02,0),0.022,'white',N=6)
tube(V,(-0.02,Hp,0),(Lf+0.02,Hp,0),0.02,'white',N=6)
tube(V,(0,0.35,0),(Lf,0.35,0),0.016,'white',N=6)
V=[(x-Lf/2,y,z,*r) for (x,y,z,*r) in V]
write('fences/pipe_fence_3m.obj',V,lod=600)
