import numpy as np
from PIL import Image, ImageFilter
def _noise(rng,sc,h,w):
    n=rng.normal(0,1,(h//sc+2,w//sc+2)); n=np.array(Image.fromarray(n.astype(np.float32),'F').resize((w,h),Image.BICUBIC)); return (n-n.min())/np.ptp(n)
def weather(a,seed=0,strength=1.0):
    """plywood sign weathering: veneer grain showing through, chipped edges, splash dirt at bottom, grey bleaching, streaks"""
    rng=np.random.default_rng(seed); h,w,_=a.shape; a=a.astype(float)
    grain=np.sin(np.linspace(0,140*w/256,w)[None,:]*(1+0.15*_noise(rng,40,h,w))+_noise(rng,25,h,w)*9)*0.5+0.5
    a*=(0.96+0.04*grain[...,None]*strength)                                       # veneer grain under the paint
    yy,xx=np.mgrid[0:h,0:w]; edge=np.minimum.reduce([xx,w-1-xx,yy,h-1-yy]).astype(float)
    chip=(_noise(rng,4,h,w)>0.62)&(edge<0.035*min(h,w)*(0.6+_noise(rng,8,h,w)))
    ply=np.array([158,132,98])*(0.8+0.3*grain[...,None])
    a[chip]=ply[chip]                                                            # chipped paint on the edges
    m=np.clip((_noise(rng,5,h,w)-0.83)/0.05,0,1)[...,None]*strength; a=a*(1-m)+ply*m   # small spots worn through
    t=np.linspace(0,1,h)[:,None,None]; splash=np.clip((t-0.7)/0.3,0,1)**1.5*(0.5+0.5*_noise(rng,3,h,w)[...,None])
    a=a*(1-0.45*splash*strength)+np.array([95,82,62])*0.45*splash*strength        # mud splash at the bottom
    st=np.zeros((h,w))
    for i in range(int(18*strength)):
        x=rng.integers(0,w-2); y0=rng.integers(0,h//2); L=rng.integers(h//6,h//2)
        st[y0:y0+L,x:x+rng.integers(1,3)]+=np.linspace(0.35,0,len(range(y0,min(h,y0+L))))[:,None]
    st=np.array(Image.fromarray((st*255).clip(0,255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)))/255.
    a=a*(1-st[...,None]*0.5)+np.array([110,100,85])*st[...,None]*0.5            # rain streaks
    grey=a.mean(2,keepdims=True); a=a*0.9+grey*0.1                               # slight sun bleaching
    return np.clip(a,0,255)
