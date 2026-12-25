# UA_Airfields_Library: RD-1 taxiway sign on the same A-frame base as the runway edge marker
# NOTE: writes the texture only; the OBJ comes from make_aframe_signs.py (correct winding/normals).
# (was: grass runway edge marker - A-frame ("tent") of two plywood panels on end trestles.
# -Z face (towards the 10 end when placed) plain white; +Z face red | wide white | red.
import numpy as np, os, sys
from weather import weather
from PIL import Image
from library_paths import SRC, object_path, texture_path
rng=np.random.default_rng(13); S=256
def noise(sc,w=S):
    n=rng.normal(0,1,(S//sc+2,w//sc+2)); n=np.array(Image.fromarray(n.astype(np.float32),'F').resize((w,S),Image.BICUBIC)); return (n-n.min())/np.ptp(n)
def ply(col,w=S,wear=0.8):
    g=np.sin(np.linspace(0,40*w/S,w)[None,:]+noise(30,w)*5)*0.5+0.5
    a=np.ones((S,w,3))*np.array(col,float)*(0.96+0.04*g[...,None])*(0.96+0.05*noise(6,w)[...,None])
    m=np.clip((noise(10,w)-wear)/0.1,0,1)[...,None]; return a*(1-m)+np.array([150,128,98])*m
def dirt(a): return a*(1-0.12*np.clip(np.linspace(-1,1,S)[:,None,None],0,1)**2)
red=ply((188,38,34),2*S); striped=ply((252,252,248),2*S); k=int(round(2*S*0.24)); striped[:,:k]=red[:,:k]; striped[:,2*S-k:]=red[:,2*S-k:]
white=ply((252,252,248),2*S)
art=np.array(Image.open(os.path.join(SRC,'reference','taxiway_1_art.png')).convert('RGB').resize((2*S,S),Image.LANCZOS)).astype(float)
tex=np.zeros((2*S,4*S,3)); tex[:S,:2*S]=art; tex[S:,:2*S]=art; tex[:S,2*S:3*S]=ply((150,128,98)); tex[:S,3*S:]=ply((252,252,248),wear=0.8)
tex[:S,:2*S]=weather(tex[:S,:2*S],1); tex[S:,:2*S]=weather(tex[S:,:2*S],2)
Image.fromarray(np.clip(tex,0,255).astype(np.uint8)).save(texture_path('taxiway_1_aframe.png'))
U={'striped':(0.002,0.502,0.498,0.998),'white':(0.002,0.002,0.498,0.498),'raw':(0.502,0.502,0.748,0.998),'paint':(0.752,0.502,0.998,0.998)}
V=[]; VP=[]   # VP: painted sign faces, drawn last with polygon offset so nothing z-fights through them
def quad(q,n,uv,dst=None):
    for i in (0,1,2,0,2,3): (V if dst is None else dst).append((*q[i],*n,*uv[i]))
def prism(a,b,c,d,t,mat_front,mat_back,mat_edge):
    # thin slab: front face a,b,c,d (counterclockwise seen from outside), thickness t inward along -normal
    a,b,c,d=map(np.array,(a,b,c,d)); n=np.cross(b-a,d-a); n/=np.linalg.norm(n); o=-n*t
    f=[a,b,c,d]; bk=[p+o for p in f]
    def uv(m): u0,v0,u1,v1=U[m]; return [(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
    painted=mat_front in ('white','striped')
    quad(f,tuple(n),uv(mat_front),VP if painted else None)
    if painted:   # sign panel: single painted face + plain plywood inner face well inside (no edges, nothing can show through)
        bi=[p-n*0.05 for p in f]; quad([bi[1],bi[0],bi[3],bi[2]],tuple(-n),uv(mat_back)); return
    quad([bk[1],bk[0],bk[3],bk[2]],tuple(-n),uv(mat_back))
    for i in range(4):
        p,q=f[i],f[(i+1)%4]; pb,qb=bk[i],bk[(i+1)%4]; e=np.cross(q-p,o); e/=np.linalg.norm(e)+1e-9
        quad([p,pb,qb,q],tuple(e),uv(mat_edge))
L=0.93; Hh=0.42; B=0.20; T=0.018
for s,mat in ((-1,'white'),(1,'striped')):
    a=(-L/2,0,s*B); b=(L/2,0,s*B); c=(L/2,Hh,0.019*s); d=(-L/2,Hh,0.019*s)
    if s<0: a,b,c,d=b,a,d,c
    prism(a,b,c,d,T,mat,'raw','raw')
# end trestles: two legs + crossbar, set 3 cm inside each end
leg=0.035
for x in (-L/2+0.05,L/2-0.05):
    for s in (-1,1):
        p0=np.array([x,0,s*(B-0.09)]); p1=np.array([x,Hh-0.14,0])
        t=(p1-p0)/np.linalg.norm(p1-p0); w=np.array([leg/2,0,0])
        nrm=np.cross(t,[1,0,0]); nrm/=np.linalg.norm(nrm); nrm*=-s if nrm[2]*s<0 else 1
        prism(p0-w,p0+w,p1+w,p1-w,leg,'paint','paint','paint') if s>0 else prism(p0+w,p0-w,p1-w,p1+w,leg,'paint','paint','paint')
    yb=0.16; zb=(B-0.05)*(1-yb/Hh)
    prism((x-leg/2,yb,-zb),(x-leg/2,yb,zb),(x-leg/2,yb+0.05,zb-0.02),(x-leg/2,yb+0.05,-zb+0.02),leg,'paint','paint','paint')
nb=len(V); V=V+VP
n=len(V); Lns=["I","800","OBJ","","TEXTURE\t../../textures/taxiway_1_aframe.png","POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]+["VT\t"+"\t".join('%.4f'%a for a in v) for v in V]+[""]+["IDX\t%d"%i for i in range(n)]+["","ATTR_LOD\t0\t2500","TRIS\t0 %d"%nb,"ATTR_poly_os\t2","TRIS\t%d %d"%(nb,n-nb),""]
print(n//3)
