import numpy as np,sys,time
from numba import njit,prange
from PIL import Image,ImageFilter
from math import *
T=np.load("build/die.npy")
for _c,_r in((0,1.3),(1,1.5),(2,1.0)):T[...,_c]=np.asarray(Image.fromarray(T[...,_c].copy()).filter(ImageFilter.GaussianBlur(_r*.6)))
lam=np.arange(380,721.)
def g(x,m,a,b):return np.exp(-.5*((x-m)/np.where(x<m,a,b))**2)
X=1.056*g(lam,599.8,37.9,31)+.362*g(lam,442,16,26.7)-.065*g(lam,501.1,20.4,26.2)
Y=.821*g(lam,568.8,46.9,40.5)+.286*g(lam,530.9,16.3,31.1);Z=1.217*g(lam,437,11.8,36)+.681*g(lam,459,26,13.8)
SP=np.stack([3.24*X-1.537*Y-.499*Z,-.969*X+1.876*Y+.042*Z,.056*X-.204*Y+1.057*Z],1)
SP=(SP-np.minimum(SP.min(1,keepdims=True),0)*.35).clip(0)
k=np.exp(-.5*(np.arange(-30,31)/11.)**2);k/=k.sum();SP=np.stack([np.convolve(SP[:,c],k,'same') for c in range(3)],1)
SP=SP/SP.sum(0)*len(lam);SP=np.ascontiguousarray(.93*SP+.07*SP.mean(1,keepdims=True))*np.array([1.,.8,1.15])
_st=[(0,"f7d892"),(60,"f6d090"),(100,"f5c2a0"),(135,"f3b2b8"),(170,"f0a6c2"),(205,"e6b0d6"),(235,"c6bdf0"),(262,"acd0f8"),(295,"a2defa"),(340,"b4ecfc")]
_l=lambda h:np.array([((int(h[i:i+2],16)/255+.055)/1.055)**2.4 for i in(0,2,4)])
SP=np.stack([np.interp(np.arange(341),[a for a,_ in _st],[_l(h)[c] for _,h in _st]) for c in range(3)],1);SP=np.ascontiguousarray(SP*np.array([1.25,1.1,1.25]))
KT=np.array([[.42,.36,.40],[.39,.38,.42],[.43,.35,.41],[.44,.39,.34],[.38,.39,.42]])
@njit(inline="always")
def spec(q,SP,w,e):
    z=(q-380)%680
    if z>=340:z=679.99-z
    i=int(z);e[0]+=SP[i,0]*w;e[1]+=SP[i,1]*w;e[2]+=SP[i,2]*w
@njit(inline="always")
def hsh(a,b,c):
    h=(a*374761393+b*668265263+c*1274126177)&0xffffffff
    h=((h^(h>>13))*1103515245)&0xffffffff
    return ((h^(h>>16))&0xffffff)/16777216.
@njit
def vn(x,y,c):
    i=int(floor(x));j=int(floor(y));u=x-i;v=y-j;u=u*u*(3-2*u);v=v*v*(3-2*v)
    return (hsh(i,j,c)*(1-u)+hsh(i+1,j,c)*u)*(1-v)+(hsh(i,j+1,c)*(1-u)+hsh(i+1,j+1,c)*u)*v
@njit
def dust(x,y):
    o=0.
    for k,(cs,pr,rm) in enumerate(((.03,.07,.0007),(.11,.08,.0015))):
        i=int(floor(x/cs));j=int(floor(y/cs))
        if hsh(i,j,50+k)<pr:
            a=6.283*hsh(i,j,53+k);dx=x-(i+.2+.6*hsh(i,j,56+k))*cs;dy=y-(j+.2+.6*hsh(i,j,59+k))*cs
            r=rm*(.35+.65*hsh(i,j,62+k));u=(dx*cos(a)+dy*sin(a))/(r*(1+1.6*hsh(i,j,65+k)));v=(dy*cos(a)-dx*sin(a))/r
            w=u*u+v*v*(1+.5*sin(5*u))
            if w<1:o=max(o,(.35+.65*hsh(i,j,68+k))*(1-.5*w))
    return o
@njit(parallel=True,fastmath=True)
def render(W,H,spp,cam,R,U,F,t,foc,ap,sc,G,T,SP,KT,ex):
    out=np.zeros((H,W,3));th,tw=T.shape[:2];asp=th/tw
    for j in prange(H):
        e=np.zeros(3)
        for i in range(W):
            e[:]=0
            for s in range(spp):
                rx=(i/W-.5)*2;ry=(j/H-.5)*2;sg=W/3840*(.42+.12*(rx*rx+ry*ry)*.5)
                if np.random.random()<.04: sg*=2.5
                px=((i+.5+np.random.normal()*sg)/W*2-1)*t;py=(1-(j+.5+np.random.normal()*sg)/H*2)*t*H/W
                a=6.2831853*np.random.random();rr=ap*sqrt(np.random.random());lx=rr*cos(a);ly=rr*sin(a)
                qx=px*foc-lx;qy=py*foc-ly
                ox=cam[0]+R[0]*lx+U[0]*ly;oy=cam[1]+R[1]*lx+U[1]*ly;oz=cam[2]+R[2]*lx+U[2]*ly
                dx=F[0]*foc+R[0]*qx+U[0]*qy;dy=F[1]*foc+R[1]*qx+U[1]*qy;dz=F[2]*foc+R[2]*qx+U[2]*qy
                if dz>=0:continue
                tt=-oz/dz;x=ox+dx*tt;y=oy+dy*tt
                v=y/asp;p=T[int((v-floor(v))*th)%th,int((x-floor(x))*tw)%tw]
                # position across the frame drives the (single) diffraction order; slight curvature
                X=px/t;Y=py/t
                q=G[0]+G[1]*X+G[2]*Y+G[3]*(X*X+Y*Y)+G[4]*X*Y
                f=p[0]/255.;f=f*f
                di=int(floor(x));dj=int(floor(v))
                n1=vn(x*1.7,y*1.7,1)-.5;n2=vn(x*7,y*7,2)-.5;n3=vn(x*60,y*60,3)-.5;n4=vn(x*330,y*330,4)-.5
                q+=26*n1+9*n2+(hsh(di,dj,9)-.5)*12+(p[3]-2)*1.5
                hx=X+.12;hy=Y+.02;li=.42+.88*exp(-(hx*hx*.7+hy*hy*1.7))
                li*=1+.35*n1+.25*n2+.22*n3+.38*n4
                spec(q,SP,f*li,e)
                sh=f*li*li*.05+.012*li;e[0]+=sh;e[1]+=sh*.97;e[2]+=sh*.93
                du=dust(x,y)*(.35+li)*.62;e[0]+=du;e[1]+=du*.97;e[2]+=du*.92
                # secondary structures: other pitch, so other colours, much weaker
                c=p[2]/255.;kt=KT[p[3]]
                spec(q+(p[3]-2)*26,SP,c*c*.21*li,e)
                b=.10*c+.006+.02*f
                l=p[1]/255.;l=l*l*.30*li
                e[0]+=b*kt[0]+l*.80;e[1]+=b*kt[1]+l*.70;e[2]+=b*kt[2]+l*.76
            for c in range(3):out[j,i,c]=e[c]*ex/spp
    return out
#        cam xy z, target, roll, fov, aperture, gradient, exposure
SC=dict(
 ultra=((.42,-.62,.98),(.505,.235),-20,45,.0010,(545,-128,52,8,0,.3,-.2),.72),
 bridge=((.40,-.22,.50),(.515,.215),-24,45,.0007,(545,-128,52,8,0,.3,-.2),.72))
import os
OFF=dict(macro=tuple(map(float,os.environ.get('OFF','0,0').split(','))))
def blur(o,sg):
    n=int(3*sg);k=np.exp(-.5*(np.arange(-n,n+1)/sg)**2);k/=k.sum()
    for ax in(0,1):
        q=np.pad(o,[(n,n) if a==ax else (0,0) for a in range(3)],mode='edge');L=o.shape[ax]
        o=sum(w*(q[i:i+L] if ax==0 else q[:,i:i+L]) for i,w in enumerate(k))
    return o
def go(n,W,spp,out):
    H=W*10//16;c,tg,roll,fov,ap,G,ex=SC[n];c=np.array(c,float);F=np.array([*tg,0.])-c;D=np.linalg.norm(F);F/=D
    R=np.cross(F,[0,0,1.]);R/=np.linalg.norm(R);U=np.cross(R,F);a=radians(roll);R,U=R*cos(a)+U*sin(a),U*cos(a)-R*sin(a)
    if n in OFF:
        gx,gy=OFF[n];hw=D*tan(radians(fov)/2);u=np.array([U[0],U[1],0.]);u/=np.linalg.norm(u);rr=np.array([R[0],R[1],0.])
        c=c-rr*gx*hw+u*gy*hw
    t=time.time();o=render(W,H,spp,c,R,U,F,tan(radians(fov)/2),D,ap,1.,np.array(G,float),T,SP,KT,ex)
    rng=np.random.default_rng(3);k=W/3840
    o=o*1.35
    o=o*.90+blur(o,5*k)*.06+blur(o,28*k)*.03+small(o,130*k)*.016      # veiling glare / halation
    # lateral chromatic aberration
    for ch,sc in((0,1.0001),(2,.9999)):
        a=1/sc;o[...,ch]=np.asarray(Image.fromarray(o[...,ch].astype(np.float32)).transform((W,H),Image.AFFINE,(a,0,W/2*(1-a),0,a,H/2*(1-a)),Image.BILINEAR))
    yy,xx=np.mgrid[0:H,0:W];v=((xx/W-.5)**2+((yy/H-.5)*.8)**2);o*=(1-.6*v)[...,None]
    o=np.maximum(o,0)
    gl=o@np.array([.25,.6,.15]);o=gl[...,None]+(o-gl[...,None])*1.06;o=np.maximum(o,0)
    a=1-np.exp(-1.55*o);m=o.max(-1,keepdims=True);b=o*(1-np.exp(-1.55*m))/np.maximum(m,1e-6);o=.3*a+.7*b   # film-like: brights lose saturation
    # shot + read noise, slightly correlated like demosaiced sensor data
    nz=rng.normal(0,1,o.shape)*.45+rng.normal(0,1,o.shape[:2])[...,None]*.9
    nz=blur(nz,.62)*1.9;o=o+nz*np.sqrt(np.maximum(o,0)*.00016+.0000022)
    o=np.maximum(o+.0003,0);o=np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,1e-9)**(1/2.4)-.055)
    import grade
    a=(o.clip(0,1)*255)[4:-4,4:-4];a=np.stack([np.asarray(Image.fromarray(a[...,c].astype(np.float32)).resize((W,H),Image.BICUBIC)) for c in range(3)],-1).clip(0,255)
    im=grade.grade(a,*GR);im.save(f"{out}/{n}.png");grade.st(n,im);print(n,round(time.time()-t,1),"s",flush=True)
GR=(.027,1.7,1.30,.95)
def small(o,sg):
    f=8;h,w=o.shape[:2];q=o[:h//f*f,:w//f*f].reshape(h//f,f,w//f,f,3).mean((1,3));q=blur(q,sg/f)
    return np.stack([np.asarray(Image.fromarray(q[...,c].astype(np.float32)).resize((w,h),Image.BICUBIC)) for c in range(3)],-1)
if __name__=="__main__":
    os.makedirs(sys.argv[4],exist_ok=True)
    for n in sys.argv[1].split(","):go(n,int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
