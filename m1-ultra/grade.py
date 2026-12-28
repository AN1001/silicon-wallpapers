from PIL import Image
import numpy as np,sys
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def enc(o):return np.where(o<=.0031308,12.92*o,1.055*np.maximum(o,1e-9)**(1/2.4)-.055)
def grade(im,bp,ex,con,sat):
    o=lin(np.asarray(im,np.float32)/255)
    q=o-bp;o=.5*(q+np.sqrt(q*q+(bp*.25)**2))*ex   # lift haze off each channel
    # soft black point on brightness, then contrast around mid grey (hue preserved)
    m=o.max(-1,keepdims=True)
    t=.25*(m/.25)**con
    o=o*t/np.maximum(m,1e-5)
    Y=(o@np.array([.25,.6,.15],np.float32))[...,None];o=np.maximum(Y+(o-Y)*sat,0)
    m=o.max(-1,keepdims=True);k=np.where(m>.45,.45+.5*(1-np.exp(-(m-.45)/.5)),m);o=o*k/np.maximum(m,1e-6)
    return Image.fromarray((enc(o).clip(0,1)*255+.5).astype(np.uint8))
def st(n,im):
    a=np.asarray(im.resize((1200,750),1),float);mx=a.max(-1);mn=a.min(-1)
    print(n,'luma pct 5/25/50/75/95',np.percentile(a.mean(-1),[5,25,50,75,95]).round(),'sat',round(float(((mx-mn)/np.maximum(mx,1)).mean()),2))
V=dict(A=(.016,1.6,1.12,1.0),B=(.021,1.6,1.22,.98))
if __name__=="__main__":          # grade.py <A|B> <in.png> <out.png>
    g=grade(Image.open(sys.argv[2]),*V[sys.argv[1]]);g.save(sys.argv[3]);st("final",g)
