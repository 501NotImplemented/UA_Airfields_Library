# UA_Airfields_Library: stone pillars + welded yellow-profile panels with rusty chain-link (rabitz) mesh
import numpy as np, os
from PIL import Image, ImageDraw, ImageFilter
from library_paths import object_path, texture_path
rng=np.random.default_rng(5)
W,H=512,512
img=np.zeros((H,W,4),np.float32)
# --- top band (v 0.5..1 -> rows 0..255): chain-link mesh, tiles horizontally (u wraps)
band=Image.new('RGBA',(W,256),(0,0,0,0)); d=ImageDraw.Draw(band)
n_v=28; step=256/n_v                     # 28 diamonds over 1.4 m (50 mm mesh)
n_u=int(round(W/step)); stepu=W/n_u
for i in range(-n_u,2*n_u):
    for k in range(n_v+1):
        x=i*stepu; y=k*step
        col=tuple(int(c) for c in rng.normal([118,72,44],10).clip(0,255))+(255,)
        d.line([(x,y),(x+stepu/2,y+step/2),(x,y+step)],fill=col,width=2)
        d.line([(x+stepu/2,y+step/2),(x+stepu,y)],fill=col,width=2)
b=np.array(band).astype(np.float32)
img[:256]=b
# --- bottom band (v 0..0.5 -> rows 256..511): yellow paint | stone | dark rust
def noise(h,w,sc):
    n=rng.normal(0,1,(h//sc+2,w//sc+2)); n=np.array(Image.fromarray(n.astype(np.float32),'F').resize((w,h),Image.BICUBIC)); return (n-n.min())/np.ptp(n)
cw=W//3
yel=np.ones((256,cw,3))*[222,180,40]; yel*=(0.85+0.25*noise(256,cw,12)[...,None])
m=noise(256,cw,10); rust=np.clip((m-0.68)/0.08,0,1)[...,None]; yel=yel*(1-rust)+np.array([120,70,40])*rust
st=np.ones((256,cw,3))*[150,145,135]; sn=noise(256,cw,6); st*=(0.7+0.45*sn[...,None])

st[:,::cw//3]*=1.0
dark=np.ones((256,W-2*cw,3))*[90,60,40]*(0.8+0.4*noise(256,W-2*cw,8)[...,None])
img[256:,:cw,:3]=yel; img[256:,cw:2*cw,:3]=st; img[256:,2*cw:,:3]=dark; img[256:,:,3]=255
Image.fromarray(np.clip(img,0,255).astype(np.uint8),'RGBA').save(texture_path('framed_mesh_stone_posts.png'))
M=0.006
UV={'yellow':(0+M,0+M,1/3-M,0.5-M),'stone':(1/3+M,0+M,2/3-M,0.5-M),'rust':(2/3+M,0+M,1-M,0.5-M)}
def quad(V,q,n,uv,double=False):
    for i in (0,1,2,0,2,3): V.append((*q[i],*n,*uv[i]))
    if double:
        nn=tuple(-a for a in n)
        for i in (0,2,1,0,3,2): V.append((*q[i],*nn,*uv[i]))
def box(V,c0,c1,mat):
    (x0,y0,z0),(x1,y1,z1)=c0,c1; u0,v0,u1,v1=UV[mat]; uv=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
    F=[((1,0,0),[(x1,y0,z0),(x1,y0,z1),(x1,y1,z1),(x1,y1,z0)]),((-1,0,0),[(x0,y0,z1),(x0,y0,z0),(x0,y1,z0),(x0,y1,z1)]),
       ((0,1,0),[(x0,y1,z0),(x1,y1,z0),(x1,y1,z1),(x0,y1,z1)]),
       ((0,0,1),[(x1,y0,z1),(x0,y0,z1),(x0,y1,z1),(x1,y1,z1)]),((0,0,-1),[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)])]
    for n,q in F: quad(V,q,n,uv)
def write(name,V):
    n=len(V); L=["I","800","OBJ","","TEXTURE\t../../textures/framed_mesh_stone_posts.png","POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]
    L+=["VT\t"+"\t".join("%.4f"%a for a in v) for v in V]+[""]
    for i in range(0,n,10):
        c=list(range(i,min(i+10,n))); L.append("IDX10\t"+"\t".join(map(str,c)) if len(c)==10 else "\n".join("IDX\t%d"%k for k in c))
    L+=["","ATTR_LOD\t0\t1200","ATTR_no_blend\t0.5","TRIS\t0 %d"%n,""]
    open(object_path(name),'w').write("\n".join(L)); print(name,n//3,'tris')
PW=0.13; PH=1.65; PANEL=2.5; FH=1.5; FY=0.1; pr=0.02
def pillar(V,x):
    box(V,(x-PW/2,0,-PW/2),(x+PW/2,PH,PW/2),'stone')
def panel(V,x0,x1):
    # welded yellow rectangular profile frame 40x20
    box(V,(x0,FY,-pr),(x1,FY+0.04,pr),'yellow'); box(V,(x0,FY+FH-0.04,-pr),(x1,FY+FH,pr),'yellow')
    box(V,(x0,FY,-pr),(x0+0.04,FY+FH,pr),'yellow'); box(V,(x1-0.04,FY,-pr),(x1,FY+FH,pr),'yellow')
    for y in (FY+0.6,FY+1.1):                                     # brackets into pillars
        box(V,(x0-0.03,y,-0.012),(x0,y+0.04,0.012),'rust'); box(V,(x1,y,-0.012),(x1+0.03,y+0.04,0.012),'rust')
    # mesh: u tiles horizontally (2.8 m per texture width), v covers the 0.5..1 band once
    mx0,mx1=x0+0.04,x1-0.04; my0,my1=FY+0.04,FY+FH-0.04
    um=lambda x:(x-mx0)/((256/28*28)/256*1.4*2)   # 1.4 m band height <-> 256 px; 512 px width = 2.8 m
    q=[(mx0,my0,0),(mx1,my0,0),(mx1,my1,0),(mx0,my1,0)]
    uv=[(um(mx0),0.5+0.004),(um(mx1),0.5+0.004),(um(mx1),1-0.004),(um(mx0),1-0.004)]
    quad(V,q,(0,0,1),uv,double=True)
# one segment = pillar at x=0 + panel to the next pillar (pitch PW+PANEL); end pillar is a separate object
V=[]; pillar(V,0.0); panel(V,PW/2+0.03,PW/2+0.03+PANEL-0.06)
pitch=PW+PANEL-0.0
V=[(x-pitch/2,y,z,*r) for (x,y,z,*r) in V]   # origin at segment centre: place segments every 2.86 m
write('fences/framed_mesh_stone_posts_segment.obj',V)
V=[]; pillar(V,0.0); write('fences/framed_mesh_stone_posts_post.obj',V)
print('pitch',pitch)
