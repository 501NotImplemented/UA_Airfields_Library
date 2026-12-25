# UA_Airfields_Library: benches made of Euro pallets (raw wood / white painted)
import numpy as np, os
from PIL import Image, ImageFilter
from library_paths import object_path, texture_path
rng=np.random.default_rng(21)
W,H=512,512
def noise(h,w,sc):
    n=rng.normal(0,1,(h//sc+2,w//sc+2)); n=np.array(Image.fromarray(n.astype(np.float32),'F').resize((w,h),Image.BICUBIC)); return (n-n.min())/np.ptp(n)
def wood(base,paint=None):
    h,w=H,W//2
    g=np.sin(np.linspace(0,90,w)[None,:]+noise(h,w,40)*6)*0.5+0.5   # grain runs along v
    img=np.array(base,float)[None,None,:]*(0.8+0.25*g[...,None])*(0.85+0.2*noise(h,w,8)[...,None])
    for k in range(6):   # knots
        cx,cy=rng.integers(10,w-10),rng.integers(10,h-10); yy,xx=np.ogrid[:h,:w]
        m=np.exp(-(((xx-cx)/5)**2+((yy-cy)/9)**2)); img*=1-0.45*m[...,None]
    img*=1-0.25*np.clip((noise(h,w,30)-0.6)/0.3,0,1)[...,None]       # grey weathering
    img=img*0.85+np.array([128,124,118])*0.15
    if paint is not None:
        m=noise(h,w,5); keep=np.clip((m-0.2)/0.08,0,1)[...,None]       # paint worn off in small spots
        p=np.array(paint,float)*(0.85+0.15*noise(h,w,6)[...,None])
        img=img*(1-keep)+p*keep
    return img
tex=np.zeros((H,W,3)); tex[:, :W//2]=wood((176,140,98)); tex[:, W//2:]=wood((176,140,98),paint=(214,214,206))
Image.fromarray(np.clip(tex,0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4)).save(texture_path('pallet_benches.png'))
UV={'raw':(0.01,0.01,0.49,0.99),'white':(0.51,0.01,0.99,0.99)}
def box(V,c0,c1,mat,R=None,T=(0,0,0)):
    (x0,y0,z0),(x1,y1,z1)=c0,c1; u0,v0,u1,v1=UV[mat]
    # u across the board's short side, v along its long side -> grain follows the board
    lx,lz=x1-x0,z1-z0; along_x=lx>=lz
    F=[((1,0,0),[(x1,y0,z0),(x1,y0,z1),(x1,y1,z1),(x1,y1,z0)]),((-1,0,0),[(x0,y0,z1),(x0,y0,z0),(x0,y1,z0),(x0,y1,z1)]),
       ((0,1,0),[(x0,y1,z0),(x1,y1,z0),(x1,y1,z1),(x0,y1,z1)]),((0,-1,0),[(x0,y0,z1),(x1,y0,z1),(x1,y0,z0),(x0,y0,z0)]),
       ((0,0,1),[(x1,y0,z1),(x0,y0,z1),(x0,y1,z1),(x1,y1,z1)]),((0,0,-1),[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)])]
    su=rng.uniform(0,0.6); sv=rng.uniform(0,0.4)
    for n,q in F:
        uv=[]
        for p in q:
            a=(p[2]-z0)/max(lz,1e-6) if along_x else (p[0]-x0)/max(lx,1e-6)
            b=(p[0]-x0)/max(lx,1e-6) if along_x else (p[2]-z0)/max(lz,1e-6)
            uv.append((u0+(u1-u0)*(su+0.35*a), v0+(v1-v0)*(sv+0.55*b)))
        qq=[np.array(p) for p in q]; nn=np.array(n,float)
        if R is not None: qq=[R@p for p in qq]; nn=R@nn
        qq=[p+np.array(T) for p in qq]
        for i in (0,1,2,0,2,3): V.append((*qq[i],*nn,*uv[i]))
def pallet(V,mat,R=None,T=(0,0,0)):
    # Euro pallet 1200 (x) x 800 (z) x 144 (y), origin at corner
    for zc,wdt in ((0.0725,0.145),(0.2475,0.1),(0.4,0.145),(0.5525,0.1),(0.7275,0.145)):
        box(V,(0,0.122,zc-wdt/2),(1.2,0.144,zc+wdt/2),mat,R,T)            # top deck boards
    for zc in (0.0725,0.4,0.7275):
        box(V,(0,0.078,zc-0.0725),(1.2,0.100,zc+0.0725),mat,R,T)           # stringer boards
        for xc in (0.0725,0.6,1.1275):
            box(V,(xc-0.0725,0.0,zc-0.05),(xc+0.0725,0.078,zc+0.05),mat,R,T)  # blocks
            box(V,(xc-0.0725,0.100,zc-0.05),(xc+0.0725,0.122,zc+0.05),mat,R,T)
    for xc in (0.0725,1.1275):
        box(V,(xc-0.0725,0.0,0),(xc+0.0725,0.022,0.8),mat,R,T)             # bottom boards
def rotx(a):
    c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def bench(mat,levels=2,name='bench'):
    V=[]
    for k in range(levels): pallet(V,mat,T=(0,k*0.144,0))
    top=levels*0.144
    # backrest: pallet standing on its long edge at the back (z=0 side), leaning back ~12 deg, deck facing the seat
    R=rotx(np.radians(-90+12))
    pallet(V,mat,R=R,T=(0,top,0.10))
    V=[(x-0.6,y,z-0.4,*r) for (x,y,z,*r) in V]
    n=len(V); L=["I","800","OBJ","","TEXTURE\t../../textures/pallet_benches.png","POINT_COUNTS\t%d\t0\t0\t%d"%(n,n),""]
    L+=["VT\t"+"\t".join("%.4f"%a for a in v) for v in V]+[""]
    for i in range(0,n,10):
        c=list(range(i,min(i+10,n))); L.append("IDX10\t"+"\t".join(map(str,c)) if len(c)==10 else "\n".join("IDX\t%d"%k for k in c))
    L+=["","ATTR_LOD\t0\t600","TRIS\t0 %d"%n,""]
    open(object_path(name),'w').write("\n".join(L)); print(name,n//3,'tris')
bench('white',2,'recreation/bench_pallet_white.obj')
bench('raw',3,'recreation/bench_pallet_wood.obj')
