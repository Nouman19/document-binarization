"""Reproducible, procedurally rendered test documents. No user data required."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib
import numpy as np
from scipy import ndimage as ndi
from pipeline import byte
from skimage.data import page

CASES = ("shadow","lamp","noise","motion","occlusion","clutter")
W,H = 640,448
def document(i):
    rng = np.random.default_rng(444+i)
    sheet = Image.new('L',(W,H),255)
    draw = ImageDraw.Draw(sheet)
    face = ['DejaVuSans','DejaVuSerif','DejaVuSansMono','DejaVuSans'][(i//6+i)%4]
    pt = [16,19,17,18][(i//6+i)%4]
    def font(size,bold=False):
        path = Path(matplotlib.get_data_path())/'fonts/ttf'/(face+('-Bold' if bold else '')+'.ttf')
        return ImageFont.truetype(str(path),size)
    def put(x,y,s,size=pt,bold=False):
        draw.text((x,y),s,font=font(size,bold),fill=0)
    label = ['Equipment log','Reading room','Field register','Supply record'][i//6]
    put(29,22,label,26,True)
    put(478,29,'ID  %04d'%(3600+i),16,True)
    put(30,70,'Station %02d     /     Section %s     /     Fall 2026'%(i+1,chr(65+i%6)))
    draw.line((30,108,608,108),fill=0,width=2)
    for x,s in zip((31,141,360,493),('Ref.','Description','Count','Status')):
        put(x,119,s,16,True)
    items = rng.permutation(['Clip file','Paper roll','Desk lamp','Blue marker','Card stock',
                             'Graph book','Ink bottle','Binder clips','Pen holder','Note pad'])
    for j,s in enumerate(items[:7]):
        y = 156+j*32
        for x,value in zip((31,141,360,493),[str(rng.integers(101,999)),s,
                         str(rng.integers(1,99)),rng.choice(['Open','Ready','Filed'])]):
            put(x,y,value)
    put(30,398,'Checked by  /  Unit %02d       Copy %d'%(i+1,i//6+1),15)
    angle = [0,1.6,-2.2,.7][i//6]
    img = np.asarray(sheet.rotate(angle,resample=Image.Resampling.BICUBIC,fillcolor=255))
    return img

def sample(i):
    clean = document(i)
    truth = clean < 128
    rng = np.random.default_rng(202600+i)
    y,x = np.mgrid[0:1:complex(H),0:1:complex(W)]
    case = CASES[i%6]
    phase = rng.uniform(-.1,.1)
    light = .76+.2*x
    strength,noise = .77,3
    if case == "shadow":
        light = .32+.64/(1+np.exp(-24*(x-.33*y-.24-phase)))
    elif case == "lamp":
        light = .24+.69*np.exp(-3*((x-.32-phase)**2+(y-.31)**2))
        strength,noise = .55,5
    elif case == "noise":
        noise = 12
    elif case == "motion":
        light = .55+.4*y
    elif case == "clutter":
        strength = .55
        for _ in range(22):
            cx,cy = rng.random(2)
            light -= .18*np.exp(-((x-cx)**2+(y-cy)**2)/.0008)
        light -= .13*(np.sin(104*y+4*x)>.94)
    a = (255-strength*(255-clean.astype(float)))*light
    if case == "motion":
        a = ndi.uniform_filter1d(a,size=[5,3,5,7][i//6],axis=1)
    if case == "occlusion":
        a[((x-.58-phase)/.19)**2+((y-.57)/.12)**2 < 1] = 52
    a = ndi.gaussian_filter(a,.48)+rng.normal(0,noise,a.shape)
    if case == 'noise':
        impulse = rng.random(a.shape)
        a[impulse<.014] = 0
        a[impulse>.986] = 255
    bgr = byte(a[...,None]*np.array([.91,.98,1.04]))
    return bgr,clean,truth

def scan():
    return page()

if __name__ == "__main__":
    import cv2
    from pipeline import paper
    for i in range(24):
        root = Path('generated')/('tune' if i<6 else 'test')/f'{i:02}_{CASES[i%6]}'
        root.mkdir(parents=True,exist_ok=True)
        a,clean,truth = sample(i)
        for name,img in [('input',a),('clean',clean),('mask',paper(truth))]:
            cv2.imwrite(str(root/(name+'.png')),img)
