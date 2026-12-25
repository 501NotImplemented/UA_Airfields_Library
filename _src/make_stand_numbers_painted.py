import numpy as np, os
from PIL import Image
# tsuniv_paint_numbers.png (старий атлас Цунева) не зберігся: скрипт лишено як опис, без цього файлу він не запуститься
src=np.array(Image.open('tsuniv_paint_numbers.png').convert('RGBA'))
CW,CH=256,128
out=np.zeros((512,2048,4),np.uint8)       # 20 cells: 8 per row, 3 rows
for n in range(1,21):
    c,r=(n-1)%8,(n-1)//8
    cell=src[r*CH:(r+1)*CH,c*CW:(c+1)*CW].copy()
    if n<10:
        a=cell[...,3]>40; cols=np.where(a.sum(0)>2)[0]
        gaps=[i for i in range(1,len(cols)) if cols[i]-cols[i-1]>6]
        x0=cols[gaps[0]] if gaps else cols[len(cols)//2]
        g=cell[:,x0-3:cols[-1]+4]; new=np.zeros_like(cell); w=g.shape[1]; s=(CW-w)//2
        new[:,s:s+w]=g; cell=new
    out[r*CH:(r+1)*CH,c*CW:(c+1)*CW]=cell
from library_paths import object_path, texture_path
Image.fromarray(out).save(texture_path('stand_numbers_painted.png'))
for n in range(1,21):
    c,r=(n-1)%8,(n-1)//8
    u0,u1=c/8,(c+1)/8; v1=1-r*CH/512; v0=1-(r+1)*CH/512
    V=[(0.8,0,-0.4,u1,v1),(0.8,0,0.4,u1,v0),(-0.8,0,0.4,u0,v0),(-0.8,0,-0.4,u0,v1)]
    vt=[V[i] for i in (0,1,2,0,2,3)]
    L=["I","800","OBJ","","TEXTURE_DRAPED\t../../textures/stand_numbers_painted.png","ATTR_layer_group_draped\tmarkings\t1","POINT_COUNTS\t6\t0\t0\t6",""]
    L+=["VT\t%g\t%g\t%g\t0\t1\t0\t%g\t%g"%(x,y,z,u,v) for x,y,z,u,v in vt]+["","IDX\t0","IDX\t1","IDX\t2","IDX\t3","IDX\t4","IDX\t5","","ATTR_draped","TRIS\t0 6",""]
    open(object_path('stand_numbers/painted_%02d.obj'%n),'w').write("\n".join(L))

