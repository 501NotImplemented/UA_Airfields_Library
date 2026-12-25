# UA_Airfields_Library: volleyball net with posts, corner flag, draped court lines
import numpy as np, os
from PIL import Image, ImageDraw
from library_paths import object_path, texture_path
rng=np.random.default_rng(9)
S=512; im=Image.new('RGBA',(S,S),(0,0,0,0)); d=ImageDraw.Draw(im)
# top half: net mesh (10 cm squares; band u0..1 -> 2.5 m, v .5..1 -> 1 m) => 25 x 10 cells
cw=S/25; ch=(S/2)/10
for i in range(26): d.line([(i*cw,0),(i*cw,S/2)],fill=(235,235,230,255),width=2)
for j in range(11): d.line([(0,j*ch),(S,j*ch)],fill=(235,235,230,255),width=2)
d.rectangle([0,0,S,12],fill=(245,245,240,255))                       # top tape
# bottom-left: white paint (posts, lines)
a=np.array(im); w=np.ones((S//2,S//2,3))*[236,236,230]*(0.88+0.12*rng.random((S//2,S//2,1)))
a[S//2:,:S//2,:3]=w; a[S//2:,:S//2,3]=255
# bottom-right: flag cloth (off-white) and wooden stick
f=np.ones((S//2,S//4,3))*[228,222,205]*(0.9+0.1*rng.random((S//2,S//4,1))); a[S//2:,S//2:3*S//4,:3]=f; a[S//2:,S//2:3*S//4,3]=255
s=np.ones((S//2,S//4,3))*[120,95,60]*(0.85+0.15*rng.random((S//2,S//4,1))); a[S//2:,3*S//4:,:3]=s; a[S//2:,3*S//4:,3]=255
Image.fromarray(a).save(texture_path('volleyball.png'))
UV={'white':(0.01,0.01,0.49,0.49),'flag':(0.51,0.01,0.74,0.49),'stick':(0.76,0.01,0.99,0.49)}
def quad(V,q,n,uv,double=False):
    for i in (0,1,2,0,2,3): V.append((*q[i],*n,*uv[i]))
    if double:
        for i in (0,2,1,0,3,2): V.append((*q[i],*[-x for x in n],*uv[i]))
def tube(V,p0,p1,r,mat,N=8):
    p0=np.array(p0,float);p1=np.array(p1,float); t=(p1-p0)/np.linalg.norm(p1-p0)
    ref=np.array([0,0,1.]) if abs(t[2])<0.9 else np.array([1.,0,0]); a=np.cross(t,ref); a/=np.linalg.norm(a); b=np.cross(t,a)
    u0,v0,u1,v1=UV[mat]
    for k in range(N):
        A0=2*np.pi*k/N; A1=2*np.pi*(k+1)/N; e0=a*np.cos(A0)+b*np.sin(A0); e1=a*np.cos(A1)+b*np.sin(A1)
        q=[p0+r*e0,p0+r*e1,p1+r*e1,p1+r*e0]; nn=[e0,e1,e1,e0]; uv=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
        for i in (0,2,1,0,3,2): V.append((*q[i],*nn[i],*uv[i]))
def write(name,V,extra=(),lod=800,hdr=()):
    n=len(V); L=["I","800","OBJ",""]+list(hdr)+["POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]
    L+=["VT\t"+"\t".join("%.4f"%a for a in v) for v in V]+[""]
    L+=["IDX\t%d"%i for i in range(n)]+[""]+list(extra)+["TRIS\t0 %d"%n,""]
    open(object_path(name),'w').write("\n".join(L)); print(name,n//3)
# net: posts at x=+-4.75, height 2.55; net 9.5 x 1.0, top at 2.43
V=[]; X=4.75
for x in (-X,X): tube(V,(x,0,0),(x,2.55,0),0.04,'white',10)
top,bot=2.43,1.43; L=2*X-0.1
q=[(-L/2,bot,0),(L/2,bot,0),(L/2,top,0),(-L/2,top,0)]; reps=L/2.5
quad(V,q,(0,0,1),[(0,0.5),(reps,0.5),(reps,0.995),(0,0.995)],double=True)
for y in (bot,top): tube(V,(-X,y,0),(X,y,0),0.004,'white',4)   # cables
write('recreation/volleyball_net.obj',V,extra=["ATTR_LOD\t0\t800","ATTR_no_blend\t0.5"],hdr=["TEXTURE\t../../textures/volleyball.png"])
# corner flag: make_small_outdoor.py
# draped court lines 9 x 18 m (outline + centre line), 5 cm wide
V=[]; w=0.05; hx,hz=4.5,9.0
def strip(x0,z0,x1,z1):
    q=[(x0,0,z0),(x1,0,z0),(x1,0,z1),(x0,0,z1)]; u=[(0.05,0.05),(0.45,0.05),(0.45,0.45),(0.05,0.45)]
    for i in (0,2,1,0,3,2): V.append((*q[i],0,1,0,*u[i]))
strip(-hx,-hz,hx,-hz+w); strip(-hx,hz-w,hx,hz); strip(-hx,-hz,-hx+w,hz); strip(hx-w,-hz,hx,hz); strip(-hx,-w/2,hx,w/2)
write('recreation/volleyball_court_lines.obj',V,extra=["ATTR_draped"],hdr=["TEXTURE_DRAPED\t../../textures/volleyball.png","ATTR_layer_group_draped\tmarkings\t1"])
