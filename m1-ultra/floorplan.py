import os;os.makedirs("build",exist_ok=True)
import numpy as np,time
from scipy.ndimage import zoom,find_objects
t0=time.time();r=np.random.default_rng(417);U=lambda a,b:int(r.integers(a,b))
W,H=7040,6080;Z=1.25;s_=lambda v:int(round(v*Z))
def blank(w,h):return [np.full((h,w),6,np.int16),np.zeros((h,w),np.int16),np.zeros((h,w),np.int16)]
def noise(w,h,p,o=3):
    n=np.zeros((h,w),np.float32);a=1.
    for k in range(o):
        g=r.random((int(h/p)+3,int(w/p)+3)).astype(np.float32);q=zoom(g,(p,p),order=1)[:h,:w] if p>1 else g[:h,:w]
        n+=a*q;a*=.5;p=max(2,int(p/2.3))
    n-=n.min();return n/max(n.max(),1e-6)
# ---------- cell-level styles ----------
def sram(w,h):
    f,s,c=blank(w,h);x=np.arange(w);y=np.arange(h);cw,ch=U(28,90),U(34,120);px,py=U(4,7),U(5,9)
    c[:]=U(80,150);c[:,x%px<2]-=65;c[y%py<2,:]-=30
    c=np.clip((c*np.kron(r.uniform(.7,1.15,(h//ch+1,w//cw+1)),np.ones((ch,cw)))[:h,:w]).astype(np.int16),0,255)
    c[:,x%cw<4]=6;c[y%ch<5,:]=6
    f[(y%(ch*2)>=ch-1)&(y%(ch*2)<ch+3),:]=U(70,150)
    dk=(x%cw>cw*.44)&(x%cw<cw*.56);c[:,dk]=np.where((y//3%2)[:,None]>0,165,20);c[(y%ch>ch-12)&(y%ch<ch-5),:]=np.where((x//4%2)[None]>0,185,30)
    if w>70:f[:,(x%(cw*2)>=cw-1)&(x%(cw*2)<cw+2)]=U(60,130)
    return f,s,c
def cloud(w,h):                      # auto-placed logic: organic density blobs with vein-like routing
    f,s,c=blank(w,h);n=noise(w,h,max(10,min(w,h)//3));m=noise(w,h,9,2)
    cells=np.kron(r.random((h//5+1,w//7+1)),np.ones((5,7)))[:h,:w];rows=(np.arange(h)%5<1)[:,None]
    c[:]=(np.clip((n-.25)*1.7,0,1)*(cells**2*.8+.2)*210);c[np.broadcast_to(rows,c.shape)]//=3
    q=np.floor(n*7);e=np.zeros((h,w),bool);e[2:]|=q[2:]!=q[:-2];e[:,2:]|=q[:,2:]!=q[:,:-2]
    f[e]=np.where(m[e]>.5,95,20);f[(cells>.93)&(n>.35)]=215
    hot=n>.8;f[hot&(cells>.45)]=130;return f,s,c
def datapath(w,h):
    f,s,c=blank(w,h);v=w<h
    L,M=(w,h) if v else (h,w);p=0
    while p<L:
        q=min(p+U(5,26),L);k=U(6,40);pat=(r.random(k)**2*190).astype(np.int16);col=np.resize(np.repeat(pat,U(1,4)),M)
        if r.random()<.18:col=np.full(M,0);g=U(90,200)
        else:g=0
        if v:c[:,p:q-1]=col[:,None];f[:,p:q-1]=np.maximum(f[:,p:q-1],g)
        else:c[p:q-1,:]=col[None];f[p:q-1,:]=np.maximum(f[p:q-1,:],g)
        p=q
    return f,s,c
def mesh(w,h):
    f,s,c=blank(w,h);a,b=U(5,9),U(5,9);x=np.arange(w)[None];y=np.arange(h)[:,None]
    g=(x%a<a//2)&(y%b<b//2+1);n=noise(w,h,40,2);c[:]=np.where(g,150*n+30,14);f[np.broadcast_to((x%(a*6)<1)|(y%(b*7)<1),f.shape)]=95;return f,s,c
def analog(w,h):
    f,s,c=blank(w,h);R=max(16,min(w,h)//U(2,4));y,x=np.mgrid[0:h,0:w]
    for cy in range(R,h,2*R+4):
        for cx in range(R,w,2*R+4):
            if cy+R*.7>h or cx+R*.7>w:continue
            Y=slice(max(cy-R,0),cy+R);X=slice(max(cx-R,0),cx+R);dx=np.abs(x[Y,X]-cx);dy=np.abs(y[Y,X]-cy)
            d=np.maximum(np.maximum(dx,dy),(dx+dy)*.7071);k=U(0,3);p=max(5,R//U(4,8))
            if k<2:f[Y,X]=np.where((d%p<p*.45)&(d<R-3)&(d>R*.22)&~((dx<p*.6)&(y[Y,X]>cy)),U(120,220),f[Y,X])
            else:c[Y,X]=np.where((d<R-4)&((x[Y,X]//4)%2==0),130,8)
    return f,s,c
def comb(w,h):
    f,s,c=blank(w,h);x=np.arange(w)[None];y=np.arange(h)[:,None];p=U(14,40);k=(y//p)%2;off=np.where(k==0,0,p//3)
    c[np.broadcast_to(((x+off)%U(6,12)<3)&(y%p>2),c.shape)]=U(70,160);f[np.broadcast_to(y%p<2,f.shape)]=U(90,190);return f,s,c
def speck(w,h):
    f,s,c=blank(w,h);s[:]=np.kron(r.integers(50,200,(h//5+1,w//5+1)),np.ones((5,5)))[:h,:w];x=np.arange(w);y=np.arange(h);k=U(50,120);s[:,x%k<4]=0;s[y%k<4,:]=0;return f,s,c
def diag(w,h):                       # 45 degree bus fan
    f,s,c=blank(w,h);y,x=np.mgrid[0:h,0:w];st=U(2,4);g=1 if r.random()<.5 else -1
    t=(x//st+g*(y//st));p=U(4,8);f[:]=np.where(t%p<p//2,np.where((t//p)%5==0,210,95),8);return f,s,c
ST=[sram,cloud,datapath,mesh,analog,comb,speck,diag]
def vor(w,h,n,cell=6,warp=9.,an=.45):   # interlocking rectilinear regions with stepped borders
    gw,gh=w//cell+1,h//cell+1;x=np.arange(gw)[None].astype(np.float32);y=np.arange(gh)[:,None].astype(np.float32)
    B=lambda k:np.kron(r.normal(0,1,(gh//k+1,gw//k+1)),np.ones((k,k)))[:gh,:gw].astype(np.float32)
    k=max(3,int((gw*gh/n)**.5/3));X=x+warp*.35*B(k)*k/4;Y=y+warp*.35*B(k)*k/4
    best=np.full((gh,gw),1e9,np.float32);lab=np.zeros((gh,gw),np.int32);sc=(gw*gh/n)**.5
    for i in range(n):
        sx,sy=r.random()*gw,r.random()*gh;a=np.exp(r.normal(0,an));wt=np.exp(r.normal(0,.35));d=np.maximum(np.abs(X-sx)/(a*wt),np.abs(Y-sy)*a/wt)
        if r.random()<.15:d=np.maximum(d,(np.abs(X-sx)+np.abs(Y-sy))*.72/wt)   # chamfered
        m=d<best;best[m]=d[m];lab[m]=i
    return np.repeat(np.repeat(lab,cell,0),cell,1)[:h,:w]+1
def part(w,h,n,mg=.5):     # clean rectangles, some merged into L/T/Z/S units, a few chamfered
    q=[(0,0,w,h)]
    for _ in range(n*3):
        if len(q)>=n:break
        a=np.array([(c-a_)*(d-b) for a_,b,c,d in q],float);i=int(np.argmax(a*r.uniform(.25,1,len(q))));x0,y0,x1,y1=q.pop(i);ww,hh=x1-x0,y1-y0
        t=r.choice([.18,.28,.36,.5,.62,.75,.84])+r.uniform(-.03,.03);v=ww>hh*r.uniform(.6,1.6)
        if v and ww>28:c=x0+int(ww*t);q+=[(x0,y0,c,y1),(c,y0,x1,y1)]
        elif hh>28:c=y0+int(hh*t);q+=[(x0,y0,x1,c),(x0,c,x1,y1)]
        else:q.append((x0,y0,x1,y1))
    id_=list(range(len(q)));sz=[1]*len(q)
    for i in r.permutation(len(q)):
        if r.random()>mg:continue
        a=q[i];cand=[]
        for j,b in enumerate(q):
            if id_[j]==id_[i]:continue
            ox=min(a[2],b[2])-max(a[0],b[0]);oy=min(a[3],b[3])-max(a[1],b[1])
            if (ox==0 and oy>16) or (oy==0 and ox>16):
                full=(ox==0 and a[1]==b[1] and a[3]==b[3]) or (oy==0 and a[0]==b[0] and a[2]==b[2])
                if not full:cand.append(j)
        if cand:
            j=cand[U(0,len(cand))];gi,gj=id_[i],id_[j]
            if id_.count(gi)+id_.count(gj)<=4:id_=[gi if z==gj else z for z in id_]
    lab=np.zeros((h,w),np.int32)
    for k,(a,b,c,d) in enumerate(q):lab[b:d,a:c]=id_[k]+1
    ex=len(q)+1
    for k,(a,b,c,d) in enumerate(q):                       # chamfer / notch a corner into a sliver unit
        ww,hh=c-a,d-b
        if min(ww,hh)>60 and r.random()<.22:
            z=int(min(ww,hh)*r.uniform(.25,.5));y,x=np.mgrid[0:z,0:z];m=(x+y)//6*6<z-4
            fx,fy=r.random()<.5,r.random()<.5;m=m[::-1] if fy else m;m=m[:,::-1] if fx else m
            lab[(slice(d-z,d) if fy else slice(b,b+z)),(slice(c-z,c) if fx else slice(a,a+z))][m]=ex;ex+=1
    return lab
def border(lab,ws):
    e=np.zeros(lab.shape,bool)
    for t in np.unique(ws):
        q=np.zeros(lab.shape,bool)
        q[t:]|=lab[t:]!=lab[:-t];q[:-t]|=lab[t:]!=lab[:-t];q[:,t:]|=lab[:,t:]!=lab[:,:-t];q[:,:-t]|=lab[:,t:]!=lab[:,:-t]
        e|=q&(ws[lab]==t)
    return e
def wire(w,h):
    a=(214+r.integers(-26,26,(h,w))).astype(np.int16)
    for _ in range(w*h//500):
        x,y,l,t=U(0,w),U(0,h),U(8,70),U(2,5)
        if r.random()<.5:a[y:y+t,x:x+l]=U(10,110)
        else:a[y:y+l,x:x+t]=U(10,110)
    return a
def unit(w,h,n,p,depth=2,chan=(2,3,5,9),br=1.,mg=.5):  # p: style weights
    f,s,c=blank(w,h);k=np.zeros((h,w),np.uint8);lab=part(w,h,n,mg);ws=np.concatenate([[2],r.choice(chan,int(lab.max()),p=[.4,.3,.2,.1])]);e=border(lab,ws);p=np.array(p,float);p/=p.sum()
    for i,o in enumerate(find_objects(lab),1):
        if o is None:continue
        hh,ww=o[0].stop-o[0].start,o[1].stop-o[1].start;m=(lab[o]==i)&~e[o]
        if ww<8 or hh<8:continue
        st=r.choice(8,p=p)
        if depth>0 and ww*hh>6000 and r.random()<(.85 if depth>1 else .62) and st not in(0,4):
            F,S,C,K=unit(ww,hh,int(np.clip(ww*hh//U(900,3000),5,44)),p,depth-1,(2,2,2,4),br*.72,mg)
        else:
            if min(ww,hh)<24 and st in(4,6):st=1
            if st==7 and max(ww,hh)>170:st=2 if r.random()<.5 else 0
            F,S,C=ST[st](ww,hh);K=np.full((hh,ww),U(0,5),np.uint8)
            if st in(1,3) and ww>70 and hh>70:      # memory macros hugging the edges of logic
                for _ in range(U(1,5)):
                    a,b=U(14,ww//2),U(12,hh//3);X=0 if r.random()<.5 else ww-a;Y=U(0,hh-b);q=sram(a,b);F[Y:Y+b,X:X+a]=q[0];C[Y:Y+b,X:X+a]=q[2]
        for A,Q in zip((f,s,c,k),(F,S,C,K)):A[o][m]=Q[m]
    f[e]=wire(w,h)[e]*br;return f,s,c,k
# ---------- die-level floorplan ----------
D=[np.full((H,W),6,np.int16),np.zeros((H,W),np.int16),np.zeros((H,W),np.int16),np.zeros((H,W),np.uint8)]
TOP=np.zeros((H,W),np.int32);nid=[0]
def flip(art,fx,fy):return [ (a[:,::-1] if fx else a)[::-1] if fy else (a[:,::-1] if fx else a) for a in art]
def place(x,y,art,mask=None,only_free=False,g=None,gc=None,tint=None):
    g=r.uniform(.6,1.2) if g is None else g;gc=r.uniform(.75,1.35) if gc is None else gc
    art=[art[0]*g,art[1],art[2]*gc,art[3] if tint is None else np.where((art[3]+tint)%5<3,tint,art[3])]
    h,w=art[0].shape;h=min(h,H-y);w=min(w,W-x);m=np.ones((h,w),bool) if mask is None else mask[:h,:w].copy()
    if only_free:m&=TOP[y:y+h,x:x+w]==0
    nid[0]+=1;TOP[y:y+h,x:x+w][m]=nid[0]
    for A,Q in zip(D,art):A[y:y+h,x:x+w][m]=Q[:h,:w][m]
def poly(w,h,rects,chamf=0):
    m=np.zeros((h,w),bool)
    for a,b,c,d in rects:m[int(b*h):int(d*h),int(a*w):int(c*w)]=1
    if chamf:
        y,x=np.mgrid[0:h,0:w];y=np.minimum(y,h-1-y)//10*10;x=np.minimum(x,w-1-x)//10*10;m&=(x+y)>chamf
    return m
#         sram cloud data mesh ana comb spk diag
LOG=[2.6,3.6,1.8,1.4,.12,.8,.12,.1];MEM=[8,1,.6,1.2,.1,.6,.2,.04];MIX=[2,2.6,1.2,1.2,1.1,1.2,.35,.18]
# performance clusters: L-shaped cores wrapped round a cross-shaped L2, coprocessor wedged at one end
cw,ch=s_(790),s_(560);cores=[*[unit(cw,ch,24,LOG) for _ in range(8)]]
lm=poly(cw,ch,[(0,0,1,.60),(0,.60,.62,1),(.62,.60,.74,.78)])
Lw,Lh=s_(1700),s_(1130);l2=unit(Lw,Lh,26,MEM,1);amx=unit(s_(330),s_(400),16,[1,1,4,3,0,1,.3,.5])
for q,Y in enumerate((660,1815)):
    X,Y=s_(75),s_(Y)
    for i in range(2):
        for j in range(2):place(X+i*(Lw-cw),Y+j*(Lh-ch),flip(cores[q*4+i*2+j],0,j),flip([lm],i,j)[0],g=1.25,gc=.9,tint=0)
    place(X+int(Lw*.40),Y+s_(365),flip(amx,0,q),poly(s_(330),s_(400),[(0,0,1,1)],s_(90)),g=1.3,gc=1.2,tint=2)
    place(X,Y,flip(l2,0,q),None,True,g=.55,gc=1.5,tint=4)
# efficiency cores, image/secure/display blocks in an irregular quarter
e=unit(s_(430),s_(400),26,LOG);em=poly(s_(430),s_(400),[(0,0,.7,1),(.7,.25,1,.8)])
place(s_(75),s_(2970),e,em);place(s_(75)+s_(440),s_(2970)+s_(90),flip(e,1,0),flip([em],1,0)[0],True)
# neural engine: 16 cores staggered round a stepped spine
nw,nh=s_(196),s_(330);ncs=[unit(nw,nh,11,[1.5,1,3,4,0,1,.2,.05]) for _ in range(5)];nm=poly(nw,nh,[(0,0,1,.8),(.18,.8,.82,1)])
for i in range(8):
    o=s_([0,34,62,34,0,-30,-30,0][i]);place(s_(85)+i*(nw+s_(12)),s_(3440)+o,ncs[(i*2)%5],nm,g=.8,gc=1.6,tint=3);place(s_(85)+i*(nw+s_(12)),s_(3860)+o,flip(ncs[(i*2+3)%5],0,1),flip([nm],0,1)[0],g=.8,gc=1.6,tint=3)
# GPU: interlocking cores, several layouts, with a large chamfered front end in the middle
gx,gw,gh=s_(1850),s_(384),s_(800);tab=s_(46);vs=[unit(gw+2*tab,gh,22,[2.4,2.2,2.2,3,.05,1,.7,.3]) for _ in range(8)]
fe=unit(s_(900),s_(860),30,[2,4.5,1.2,1.4,.3,.8,.5,.6]);place(gx+s_(1130),s_(2002),fe,poly(s_(900),s_(860),[(0,.12,1,.88),(.14,0,.80,1),(.3,0,.62,1)],s_(150)))
yy=np.arange(gh);stp=np.select([yy<gh*.22,yy<gh*.47,yy<gh*.63,yy<gh*.86],[0,tab,-tab,tab//2],0)
rows=[(660,0),(1475,1),(2602,0),(3417,1)]
for j,(Y,fy) in enumerate(rows):
    for i in range(8):
        x=np.arange(gw+2*tab)[None];l=tab+(stp if i%2 else -stp)[:,None]*(i>0);rr=tab+gw-s_(7)+(-stp if i%2 else stp)[:,None]*(i<7);m=(x>=l)&(x<rr)
        place(gx+i*gw-tab,s_(Y),flip(vs[(i*3+j*5)%8],0,fy),m[::-1] if fy else m,True,g=[.95,.7,1.1,.8][(i+j)%4],gc=[1.,1.35,.85,1.2][(i+j)%4],tint=[1,4,1,2][(i+j)%4])
# media, display and I/O engines down the right, each its own shape
x0=gx+8*gw+s_(8);x1=s_(5335);ww=x1-x0;y=s_(655)
for q,hh in enumerate((620,430,760,380,560,520,290)):
    h=s_(hh);P=[LOG,MIX,[1,1,5,2,0,2,.5,1],MEM,LOG,MIX,[1,1,1,1,6,1,1,1]][q];a=unit(ww,h+s_(60),max(8,hh//40),P);c=r.uniform(.3,.7)
    m=poly(ww,h+s_(60),[(0,0,c,1-60/(hh+60)),(c,60/(hh+60),1,1)]);place(x0,y,a,m,True);y+=h
# system cache and memory controllers: stepped banks, no two alike
for side in(0,1):
    p=s_(60);q=0
    while p<s_(5270):
        w=min(s_(U(300,560)),s_(5335)-p)
        if w<s_(120):break
        h=s_(U(225,330));a=unit(w,h,U(4,9),MEM if q%3 else MIX,1);c=r.uniform(.25,.75);d=r.uniform(.72,.95);m=poly(w,h,[(0,0,c,1),(c,0,1,d)])
        if side:a=flip(a,0,1);m=m[::-1];Y=H-s_(338)-h
        else:Y=s_(338)
        place(p,Y,a,m,True,g=.6,gc=1.5,tint=4);p+=w+4;q+=1
    # DDR PHYs
    p=s_(60)
    while p<s_(5280):
        w=min(s_(U(420,900)),s_(5335)-p);h=s_(215);a=blank(w,h)+[np.zeros((h,w),np.uint8)];x=np.arange(w);k=s_(U(34,58))
        for lo,hi,v in((.05,.36,140),(.44,.56,90),(.66,.92,70)):a[2][int(h*lo):int(h*hi),x%k<k*.78]=v
        a[2][:, (x%5)<1]//=2
        for g in(.40,.61,.95):a[0][int(h*g):int(h*g)+5]=200
        a[3][:]=U(0,5);z=w//U(3,6);an=analog(z,h-10);a[0][5:h-5,-z:]=an[0];a[2][5:h-5,-z:]=an[2]
        place(p,s_(40) if not side else H-s_(40)-h,flip(a,0,side));p+=w+6
    h=s_(70);a=unit(s_(5275),h,60,MIX,0);place(s_(60),s_(262) if not side else H-s_(262)-h,a)
# everything left over is on-chip fabric: small irregular logic
fab=unit(s_(5285),H-2*s_(330),90,[1.5,4,1.5,1,.5,1,.3,1.2],1);place(s_(50),s_(330),fab,None,True,g=.6,gc=.8)

# ---------- hand-composed CPU column (own random stream, so the rest of the die is unchanged)
nold=nid[0];fid=nold;r_main=r;r=np.random.default_rng(88)
GOOD=[3,.7,2.4,2.2,.05,1.2,0,0]
def bank(w,h,tw,th,gap=6,rail=130):          # regular grid of identical memory macros
    nx,ny=max(1,round(w/tw)),max(1,round(h/th));f,s,c=blank(w,h);xs=np.linspace(0,w,nx+1).astype(int);ys=np.linspace(0,h,ny+1).astype(int)
    T_=sram(max(np.diff(xs)),max(np.diff(ys)))
    for a in range(nx):
        for b in range(ny):
            X,Y=slice(xs[a]+gap//2,xs[a+1]-gap//2),slice(ys[b]+gap//2,ys[b+1]-gap//2);hh,ww=Y.stop-Y.start,X.stop-X.start
            f[Y,X]=T_[0][:hh,:ww][:: -1 if b%2 else 1];c[Y,X]=T_[2][:hh,:ww][:: -1 if b%2 else 1]
    for x in xs[1:-1]:f[:,x-1:x+1]=rail
    for y in ys[1:-1]:f[y-1:y+1]=rail
    return [f,s,c,np.zeros((h,w),np.uint8)]
def mac(w,h,p=15,gr=6):                      # systolic multiplier array: small L-shaped cells in groups
    f,s,c=blank(w,h);x=np.arange(w)[None];y=np.arange(h)[:,None];u,v=x%p,y%p
    c[:]=np.where((u>1)&(v>1),np.where((u<p*.5)|(v>p*.6),165,60),8);f[np.broadcast_to((u>p*.62)&(u<p*.82)&(v>2)&(v<p*.45),f.shape)]=190
    f[np.broadcast_to((x%(p*gr)<3)|(y%(p*gr)<3),f.shape)]=125;return [f,s,c,np.zeros((h,w),np.uint8)]
def rail(w,h):                               # straight bus with repeater stations
    v=h>w;L,M=(h,w) if v else (w,h);a=np.zeros((M,L),np.int16)+8;m=np.arange(M);a[(m%9<4)]=95;a[(m%45<5)]=165
    st=np.arange(L)%s_(150);a[:,st<10]=8;a[M//8:-M//8,(st>14)&(st<20)]=200;a=a.T if v else a
    return [a,np.zeros((h,w),np.int16),np.full((h,w),14,np.int16),np.zeros((h,w),np.uint8)]
def put(dst,x,y,art,ln=0,v=215):             # paste a sub-block with an outline
    h,w=art[0].shape
    for A,Q in zip(dst,art):A[y:y+h,x:x+w]=Q
    if ln:
        F=dst[0];F[y:y+ln,x:x+w]=v;F[y+h-ln:y+h,x:x+w]=v;F[y:y+h,x:x+ln]=v;F[y:y+h,x+w-ln:x+w]=v
def canvas(w,h):return blank(w,h)+[np.zeros((h,w),np.uint8)]
# matrix coprocessor: four multiplier quadrants on a control spine, register files at each end, stepped outline
Aw,Ah=s_(560),s_(372);AX=canvas(Aw,Ah);e1,sp=s_(74),s_(56);qw,qh=(Aw-2*e1-sp)//2,(Ah-s_(40))//2;Q=mac(qw,qh)
for i in(0,1):
    for j in(0,1):put(AX,e1+i*(qw+sp),j*(Ah-qh),flip(Q,i,j),5)
put(AX,e1+qw,0,unit(sp,Ah,14,GOOD,1),4);put(AX,e1,qh,rail(qw,Ah-2*qh));put(AX,e1+qw+sp,qh,rail(qw,Ah-2*qh))
for i in(0,1):put(AX,i*(Aw-e1),0,flip(bank(e1,Ah,e1,s_(62)),i,0),4)
am=poly(Aw,Ah,[(0,.2,1,.8),(e1/Aw,0,1-e1/Aw,1)])
for q,Y in enumerate((660,1815)):
    X,Y=s_(75),s_(Y);M=np.zeros((Lh,Lw),bool)
    for i in(0,1):
        for j in(0,1):M[j*(Lh-ch):j*(Lh-ch)+ch,i*(Lw-cw):i*(Lw-cw)+cw]|=flip([lm],i,j)[0]
    L2=bank(Lw,Lh,s_(120),s_(94));ax=(Lw-Aw)//2;ay=(Lh-Ah)//2
    b=s_(26);put(L2,(Lw-b)//2,0,rail(b,Lh))
    place(X,Y,L2,~M,g=.62,gc=1.35,tint=4);place(X+ax,Y+ay,AX,am&~M[ay:ay+Ah,ax:ax+Aw],g=1.05,gc=1.15,tint=2)
# efficiency cluster (two interlocking L cores round their cache) beside the image processor
x0,x1=s_(62),s_(1772);y0=s_(2958);eh=s_(455);ew=s_(410);em=poly(ew,eh,[(0,0,1,.56),(0,.56,.68,1)]);ec=unit(ew,eh,20,GOOD)
pw=2*ew+s_(8);M=np.zeros((eh,pw),bool);M[:,:ew]|=em;M[:,-ew:]|=em[:,::-1]
place(x0,y0,ec,em,g=1.15,gc=1.,tint=0);place(x0+pw-ew,y0,flip(ec,1,0),em[:,::-1],g=1.15,gc=1.,tint=0);place(x0,y0,bank(pw,eh,s_(66),s_(66)),~M,g=.62,gc=1.35,tint=4)
ix=x0+pw+s_(8);iw=x1-ix;im=poly(iw,eh,[(0,0,.62,1),(.62,0,1,.46)])
place(ix,y0,unit(iw,eh,20,GOOD),im,g=.95,gc=1.15,tint=1);place(ix,y0,bank(iw,eh,s_(80),s_(61)),~im,g=.7,gc=1.35,tint=3)
# neural engine: straight 2x8 array, each core an L round its own buffer, shared memory spine between the rows
ny=y0+eh+s_(10);nH=s_(4188)-ny;sh=s_(118);rh=(nH-sh)//2;nw=(x1-x0)//8
nc=canvas(nw,rh);hd=s_(92);put(nc,0,hd,mac(nw,rh-hd,14,5));put(nc,0,0,unit(nw,hd,9,GOOD,1),4);cm=poly(nw,rh,[(0,0,1,.70),(0,.70,.52,1)]);nb=bank(nw,rh,s_(49),s_(34))
for i in range(8):
    for j in(0,1):
        X=x0+i*nw;Y=ny if j==0 else ny+nH-rh;fx=i%2;m=flip([cm],fx,j)[0]
        place(X,Y,flip(nc,fx,j),m,g=.95,gc=1.25,tint=3);place(X,Y,flip(nb,fx,j),~m,g=.7,gc=1.4,tint=4)
S_=bank(8*nw,sh,nw//2,sh//2);b=s_(22);put(S_,0,(sh-b)//2,rail(8*nw,b));place(x0,ny+rh,S_,g=.7,gc=1.3,tint=1)
# gaps round the column become straight bus channels instead of leftover filler
cx=slice(s_(50),s_(1852));cy=slice(s_(560),s_(4310));sub_=TOP[cy,cx]
gm=np.zeros(sub_.shape,bool);gm[:, x1-cx.start:]=1;gm&=(sub_==fid)
place(x1,cy.start,rail(cx.stop-x1,cy.stop-cy.start),gm[:,x1-cx.start:],g=.75,gc=1.)
gy=s_(4180);place(cx.start,gy,bank(x1-cx.start,cy.stop-gy,s_(60),s_(40)),TOP[gy:cy.stop,cx.start:x1]==fid,g=.65,gc=1.3,tint=2)
r=r_main
# channels between units
ws=np.concatenate([[0],r.choice([4,5,7,10],nold,p=[.35,.3,.2,.15]),np.full(nid[0]-nold,4)]);sub=TOP[:,:s_(5345)];ws[0]=4;ws=ws+3;mo=border(sub,ws+9);D[0][:,:s_(5345)][mo]=8;D[2][:,:s_(5345)][mo]=10;D[1][:,:s_(5345)][mo]=0;eb=border(sub,ws);wr=np.tile(wire(1760,1520),(4,4))
D[0][:,:s_(5345)][eb]=wr[:,:s_(5345)][eb]
for A in(D[1],D[2]):A[:,:s_(5345)][eb]=0
col_=D[0][s_(640):s_(4200),:s_(1852)].copy()
# network-on-chip: wire bundles with 45 degree turns, over the top
def bundle(pts,n,g,v):
    for a in range(n):
        o=(a-n/2)*g;val=v if a%4 else min(255,v+60)
        for (xa,ya),(xb,yb) in zip(pts[:-1],pts[1:]):
            L=max(abs(xb-xa),abs(yb-ya));t=np.arange(L+1)/max(L,1);dx,dy=(xb-xa),(yb-ya)
            ox,oy=(0,o) if abs(dx)>=abs(dy) else (o,0)
            if dx and dy:ox,oy=(o,0)
            X=(xa+dx*t+ox).astype(int);Y=(ya+dy*t+oy).astype(int);ok=(X>s_(50))&(X<s_(5340))&(Y>s_(40))&(Y<H-s_(40));X,Y=X[ok],Y[ok]
            for q in range(3):D[0][np.minimum(Y+q*(abs(dx)>=abs(dy)),H-1),np.minimum(X+q*(abs(dx)<abs(dy)),W-1)]=val
for _ in range(9):
    x,y=s_(U(150,5100)),s_(U(400,4400));P=[(x,y)];hor=r.random()<.5
    for k in range(U(3,7)):
        l=s_(U(120,620))*(1 if r.random()<.6 else -1);x,y=(x+l,y) if hor else (x,y+l);P.append((x,y));d=s_(U(40,170));x+=d*(1 if r.random()<.5 else -1);y+=d*(1 if r.random()<.5 else -1);P.append((x,y));hor=not hor
    bundle(P,U(5,16),U(6,9),U(70,120))
D[0][s_(640):s_(4200),:s_(1852)]=col_
# UltraFusion edge
a,b=s_(5345),W;D[0][:,a:b]=6;D[2][:,a:b]=0;D[1][:,a:b]=0;yy=np.arange(H-60)
for q,(x0,x1,v) in enumerate(((5352,5400,0),(5408,5484,1),(5492,5524,0),(5532,5628,1))):
    x0,x1=s_(x0),s_(x1);w=x1-x0
    if v:
        x=np.arange(w);yo=0
        while yo<H-60:
            h=min(s_(U(90,260)),H-60-yo);py,px=U(11,16),U(11,16);y=np.arange(h);g=((y%py)<py*.55)[:,None]&(((x[None]+(y[:,None]//py%2)*(px//2))%px)<px*.6)
            f=np.where(g,U(165,235),22);k=U(0,4)
            if k==0:f[:, w//3:w//3+6]=6
            if k==1:f[h//2-4:h//2+4]=200
            if k==2 and h>90:q2=cloud(w//2,h//3);f[h//3:h//3+q2[0].shape[0],:w//2]=q2[0]
            f[:5]=6;D[0][30+yo:30+yo+h,x0:x1]=f;D[2][30+yo:30+yo+h,x0:x1]=np.where(g,0,60);yo+=h
    else:
        A=unit(w,H-60,150,MIX,0,(2,2,3,4))
        for i in range(4):D[i][30:H-30,x0:x1]=A[i]
def fr(t0_,t,v):
    F=D[0];F[t0_:t0_+t,:]=v;F[H-t0_-t:H-t0_,:]=v;F[:,t0_:t0_+t]=v
fr(0,8,200);fr(16,5,120);D[0][:,W-7:]=235
A=np.stack([np.clip(x,0,255).astype(np.uint8) for x in D],-1);m=125
T=np.zeros((H+2*m,2*W+2*m,4),np.uint8);T[...,0]=4;T[...,2]=20
for ax,N in((0,T.shape[1]),(1,T.shape[0])):
    p=140
    while p<N-300:
        l=U(20,150);k=U(0,4);v=U(80,200);o=U(30,60);h=U(20,50)
        q=np.full((h,l),v) if k<2 else np.where((np.arange(l)//6%2)[None]*np.ones((h,1))>0,v,8) if k==2 else np.where(np.add.outer(np.arange(h)//5,np.arange(l)//5)%2>0,v,8)
        if ax==0:T[o:o+h,p:p+l,0]=q
        else:T[p:p+l,o:o+h,0]=q.T
        p+=l+U(30,220)
T[m:m+H,m:m+W]=A;T[m:m+H,m+W:m+2*W]=A[::-1,::-1]
np.save("build/die.npy",T);print(T.shape,"bright",(T[...,0]>100).mean().round(2),"units",nid[0],round(time.time()-t0),"s")
from PIL import Image
Image.fromarray(A[...,:3]).resize((W//5,H//5),Image.LANCZOS).save("build/flat.png")
Image.fromarray(A[700:5500,:2400,:3].max(-1)).resize((1200,2400),1).save("build/crop.png")
