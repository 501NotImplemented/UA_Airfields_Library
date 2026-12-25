# UA_Airfields_Library: type-2 (v1000) fence facade: stone pillars (OBJ) + welded yellow profile panels with rusty chain-link.
# Convention taken from X-Plane's own type-2 facades: a segment runs along -Z, wall faces +X, origin at the segment start.
import os, sys
from library_paths import object_path, texture_path
P=2.63; PW=0.13; FH=1.5; FY=0.1; pr=0.02; M=0.006
UV={'yellow':(0+M,0+M,1/3-M,0.5-M)}
def segment(end_pillar):
    V=[];I=[]
    def quad(q,n,uv):
        b=len(V)
        for p,t in zip(q,uv): V.append((*p,*n,*t))
        I.extend([b,b+2,b+1,b,b+3,b+2])   # X-Plane front faces are clockwise
    def box(x0,x1,y0,y1,z0,z1):   # z0>z1 (along -Z)
        u0,v0,u1,v1=UV['yellow']; t=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
        quad([(x1,y0,z0),(x1,y0,z1),(x1,y1,z1),(x1,y1,z0)],(1,0,0),t)
        quad([(x0,y0,z1),(x0,y0,z0),(x0,y1,z0),(x0,y1,z1)],(-1,0,0),t)
        quad([(x0,y1,z0),(x1,y1,z0),(x1,y1,z1),(x0,y1,z1)],(0,1,0),t)
        quad([(x0,y0,z1),(x1,y0,z1),(x1,y0,z0),(x0,y0,z0)],(0,-1,0),t)
        quad([(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)],(0,0,1),t)
        quad([(x1,y0,z1),(x0,y0,z1),(x0,y1,z1),(x1,y1,z1)],(0,0,-1),t)
    za=-(PW/2+0.03); zb=-(P-PW/2-0.03)
    box(-pr,pr,FY,FY+0.04,za,zb); box(-pr,pr,FY+FH-0.04,FY+FH,za,zb)
    box(-pr,pr,FY,FY+FH,za,za-0.04); box(-pr,pr,FY,FY+FH,zb+0.04,zb)
    # chain-link mesh, both sides; texture band v .5..1 is 1.4 m high, 512 px = 2.8 m wide (tiles)
    mz0,mz1=za-0.04,zb+0.04; my0,my1=FY+0.04,FY+FH-0.04
    u=lambda z:(mz0-z)/2.8
    q=[(0,my0,mz0),(0,my0,mz1),(0,my1,mz1),(0,my1,mz0)]; t=[(u(mz0),0.504),(u(mz1),0.504),(u(mz1),0.996),(u(mz0),0.996)]
    quad(q,(1,0,0),t); quad([q[1],q[0],q[3],q[2]],(-1,0,0),[t[1],t[0],t[3],t[2]])
    L=["MESH 0 1500 1 %d %d"%(len(V),len(I))]
    L+=["VERTEX %.4f %.4f %.4f %.4f %.4f %.4f %.5f %.5f"%v for v in V]
    for i in range(0,len(I),12): L.append("IDX "+" ".join(map(str,I[i:i+12])))
    L.append("ATTACH_DRAPED 0 0.000 0.000 0.000 0.0")
    if end_pillar: L.append("ATTACH_DRAPED 0 0.000 0.000 %.3f 0.0"%(-P))
    return L
H=["A","1000","FACADE","","RING 0","NO_ROOF_MESH","","SHADER_WALL","TEXTURE ../../textures/framed_mesh_stone_posts.png","NO_BLEND 0.5","","OBJ framed_mesh_stone_posts_post.obj","","FLOOR Default"]
B=[]
for kind in ("SEGMENT","SEGMENT_CURVED"):
    for i,end in enumerate((False,True)):
        B+=["%s %d"%(kind,i)]+segment(end)+[""]
B+=["WALL 0 10000 0 360 Fence"]
for n in range(1,61): B.append("SPELLING "+" ".join(["0"]*(n-1)+["1"]))
open(object_path('fences/framed_mesh_stone_posts.fac'),'w').write("\n".join(H+B)+"\n")
print('ok')
