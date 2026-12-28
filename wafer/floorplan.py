import os;os.makedirs("build",exist_ok=True)
import numpy as np
W,H=6144,5376
r=np.random.default_rng(23)
F=np.full((H,W),225,np.int16)   # wiring fabric that diffracts
S=np.zeros((H,W),np.uint8)      # speckled neutral blocks
C=np.zeros((H,W),np.uint8)      # faint secondary structure
K=np.zeros((H,W),np.uint8)      # tint class
F-=(((np.arange(H)%12)<3)*22)[:,None].astype(np.int16)
F-=(((np.arange(W)%96)<5)*50)[None,:].astype(np.int16)
F+=r.integers(-16,16,(H,W),dtype=np.int16)
U=r.integers
for _ in range(52000):   # routing slots: fine dashes along both axes
    a,b=int(U(0,W)),int(U(0,H));l=int(U(20,170));t=int(U(3,8))
    if r.random()<.6:F[b:b+t,a:a+l]=int(U(5,60))
    else:F[b:b+l,a:a+t]=int(U(5,60))
F0=F.copy()
def fill(x0,y0,x1,y1,v=6): F[y0:y1,x0:x1]=v;S[y0:y1,x0:x1]=0;C[y0:y1,x0:x1]=0
def frame(x0,y0,x1,y1,t,v):
    F[y0:y0+t,x0:x1]=v;F[y1-t:y1,x0:x1]=v;F[y0:y1,x0:x0+t]=v;F[y0:y1,x1-t:x1]=v
def macro(x0,y0,x1,y1,g):
    x0+=g;y0+=g;x1-=g;y1-=g;w,h=x1-x0,y1-y0
    if w<8 or h<8:return
    fill(x0,y0,x1,y1);K[y0:y1,x0:x1]=U(0,5)
    k=r.random();xx=np.arange(w);yy=np.arange(h)
    if k<.45:   # memory: bitcell rows, column mux, word drivers
        cw,ch=int(U(40,110)),int(U(50,150))
        d=np.full((h,w),int(U(70,130)));d[:,xx%6<2]-=45;d[yy%8<2,:]-=30
        d[:,xx%cw<5]=8;d[yy%ch<6,:]=8;d=np.clip(d,0,255)
        C[y0:y1,x0:x1]=d
        if min(w,h)>120:
            m=(w//2) if w>h else None
            if w>h:F[y0+8:y1-8,x0+m-4:x0+m+4]=120
            else:F[y0+h//2-4:y0+h//2+4,x0+8:x1-8]=120
    elif k<.8:  # synthesised logic: irregular cell rows
        n=np.kron(r.random((h//10+1,w//14+1)),np.ones((10,14)))[:h,:w]
        big=np.kron(r.random((h//70+2,w//90+2)),np.ones((70,90)))[:h,:w]
        d=(n**3*170*(.35+big));d[yy%10<3,:]*=.3;C[y0:y1,x0:x1]=np.clip(d,0,255)
        F[y0:y1,x0:x1]=np.where(n>.965,150,6)
    else:       # analogue: nested rings
        for q in range(10,min(w,h)//2-6,int(U(18,40))): frame(x0+q,y0+q,x1-q,y1-q,int(U(3,7)),int(U(25,130)))
def cluster(x0,y0,x1,y1,mn,g,open_):
    w,h=x1-x0,y1-y0
    if max(w,h)<mn or (max(w,h)<mn*2.6 and r.random()<.25):
        if r.random()<open_: # exposed wiring, with small via holes
            for _ in range(w*h//5000):
                a,b=int(U(x0,x1)),int(U(y0,y1));q=int(U(4,11));F[b:min(b+q,y1),a:min(a+q*int(U(1,5)),x1)]=15
            return
        # non-rectangular: trim part of the block back to wiring
        macro(x0,y0,x1,y1,max(3,int(g*r.choice([.25,.3,.4,.5,.8,1.3]))))
        if r.random()<.22 and w>50 and h>50:
            a,b=int(w*r.uniform(.2,.45)),int(h*r.uniform(.2,.45));X=x0 if r.random()<.5 else x1-a;Y=y0 if r.random()<.5 else y1-b
            F[Y:Y+b,X:X+a]=F0[Y:Y+b,X:X+a];C[Y:Y+b,X:X+a]=0
            if r.random()<.6: macro(X,Y,X+a,Y+b,max(3,int(g*.8)))
        return
    f=r.uniform(.24,.76)
    if w>h*r.uniform(.7,1.4): m=x0+int(w*f);cluster(x0,y0,m,y1,mn,g,open_);cluster(m,y0,x1,y1,mn,g,open_)
    else: m=y0+int(h*f);cluster(x0,y0,x1,m,mn,g,open_);cluster(x0,m,x1,y1,mn,g,open_)
def slab(x0,y0,x1,y1,n):
    fill(x0,y0,x1,y1);w=(x1-x0)/n
    for i in range(n):
        a,b=int(x0+i*w+8),int(x0+(i+1)*w-8);h=y1-y0-16
        q=np.kron(r.integers(60,215,(h//8+1,(b-a)//8+1)),np.ones((8,8)))[:h,:b-a]
        S[y0+8:y1-8,a:b]=q
def pads(x0,y0,x1,y1,hor):
    fill(x0,y0,x1,y1,4);L=(x1-x0) if hor else (y1-y0);p=0
    while p<L-60:
        s=int(U(44,64));a=slice(p+8,p+s-6)
        for lo,hi,v in((.08,.42,125),(.55,.70,85),(.8,.9,60)):
            T=(y1-y0) if hor else (x1-x0);b=slice(int(T*lo),int(T*hi))
            if hor:C[y0:y1,x0:x1][b,a]=v
            else:C[y0:y1,x0:x1][a,b]=v
        p+=s
    for q in(.485,.75):
        if hor:t=int(y0+(y1-y0)*q);F[t:t+8,x0:x1]=190
        else:t=int(x0+(x1-x0)*q);F[y0:y1,t:t+8]=190
def sea(x0,y0,x1,y1): # large dark memory region with sparse wiring
    fill(x0,y0,x1,y1);cluster(x0,y0,x1,y1,520,7,0)
# --- floorplan (own design) ---
b=150
cluster(b+300,b+360,2420,1970,210,15,.05)             # peripheral controllers
sea(b+330,1990,2010,4200)                              # last-level cache
cluster(2060,1000,4720,3640,190,18,.07)                # CPU cluster
cluster(2900,1500,4000,2600,95,10,.08)                 # densely routed core centre
fill(4760,620,5640,1900);cluster(4760,620,5640,1900,300,12,.05)
for i in range(2):                                     # paired vector units
    fill(4800,2060+i*720,5600,2700+i*720);frame(4860,2120+i*720,5540,2640+i*720,14,215);cluster(4920,2180+i*720,5480,2580+i*720,170,8,.05)
slab(2440,640,4560,930,7);cluster(b+330,4210,2100,4330,150,8,.05);slab(2140,3700,3640,4180,5);slab(4860,3640,5600,4080,3)
cluster(3740,3660,4760,4240,150,15,.2)
cluster(b+300,4240,5660,H-b-350,190,15,.07)
pads(b+60,b+50,W-b-700,b+330,1);pads(b+700,H-b-330,W-b-60,H-b-50,1)
pads(b+50,b+420,b+270,3300,0);pads(W-b-270,1500,W-b-50,H-b-420,0)
cluster(W-b-640,b+50,W-b-50,b+330,150,12,.05);cluster(b+50,H-b-330,b+640,H-b-50,150,12,.05)
cluster(b+50,3360,b+270,H-b-420,120,10,.05);cluster(W-b-270,b+400,W-b-50,1440,120,10,.05)
# scribe lane + seal ring
for s in(np.s_[:100],np.s_[-100:]):
    F[s]=5;F[:,s]=5;C[s]=22;C[:,s]=22;S[s]=0;S[:,s]=0
frame(100,100,W-100,H-100,10,170);frame(122,122,W-122,H-122,6,110)
for p in range(200,W-250,150):
    if r.random()<.7:F[30:74,p:p+int(U(20,95))]=int(U(70,200))
for p in range(200,H-250,150):
    if r.random()<.7:F[p:p+int(U(20,95)),30:74]=int(U(70,200))
T=np.stack([np.clip(F,0,255).astype(np.uint8),S,C,K],-1)
np.save("build/die.npy",T);print(T.shape,"bright share",(F>100).mean().round(2))
