import numpy as np, os
from PIL import Image
# tsuniv_gse.png (старий атлас Цунева) не зберігся: скрипт лишено як опис, без цього файлу він не запуститься
g=np.array(Image.open('tsuniv_gse.png').convert('RGBA'))
band=g[88:248,0:1232].copy(); CW=80
cell=lambda i: band[:,CW*(i-1):CW*i].copy()
blank=band[:,1120:1200].copy(); post=band[:,1200:1232].copy()
clean=cell(1)[:,50:76]
def bg(w): return np.array(Image.fromarray(clean).resize((w,clean.shape[0]),Image.BICUBIC))
def glyphs(c):
    dark=(c[...,:3].mean(2)<70); rows=slice(30,135)
    cols=np.where(dark[rows].sum(0)>3)[0]; runs=[];s=cols[0];p=cols[0]
    for x in cols[1:]:
        if x>p+2: runs.append((s,p));s=x
        p=x
    runs.append((s,p)); return runs
Y0,Y1=20,142
def clear(dst,x0,x1): dst[Y0:Y1,x0:x1]=bg(x1-x0)[Y0:Y1]
def put(dst,src,srun,x0,w):
    gl=src[Y0:Y1,srun[0]-1:srun[1]+2]
    gi=np.array(Image.fromarray(gl).resize((w,gl.shape[0]),Image.BICUBIC))
    from scipy import ndimage
    mm=gi[...,:3].mean(2)<120; lab,n=ndimage.label(mm)
    if n>1:
        sizes=ndimage.sum(mm,lab,range(1,n+1)); keep=np.isin(lab,1+np.where(sizes>=0.25*sizes.max())[0]); mm=keep
    m=mm[...,None]; reg=dst[Y0:Y1,x0:x0+w]
    dst[Y0:Y1,x0:x0+w]=np.where(m,gi,reg)
out=[cell(i) for i in range(1,15)]
r13=glyphs(cell(13)); R=r13[-1]; wR=R[1]-R[0]+3
for d in range(5,10):
    c=cell(13); clear(c,r13[0][1]+2,R[1]+4); put(c,cell(d),glyphs(cell(d))[0],R[0]+2,wR-1); out.append(c)
c=cell(13); clear(c,2,R[1]+4)
L0=R[0]-1-wR-4
put(c,cell(2),glyphs(cell(2))[0],L0,wR); put(c,cell(10),glyphs(cell(10))[-1],R[0]-1,wR); c[Y0:Y1,0:L0-1]=cell(1)[Y0:Y1,0:L0-1]; out.append(c)
strip=np.concatenate(out+[blank,post],axis=1)
tex=np.zeros((256,2048,4),np.uint8); tex[...,3]=255; tex[:160,:strip.shape[1]]=strip
from library_paths import object_path, texture_path
Image.fromarray(tex).save(texture_path('stand_numbers_board.png'))
print(strip.shape)
