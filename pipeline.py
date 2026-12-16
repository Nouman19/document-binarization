"""Document binarization. Arrays are uint8; True denotes ink in internal masks."""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy import ndimage as ndi, fft

@dataclass(frozen=True)
class Settings:
    median: int = 3
    sigma: float = 0.0
    cutoff: float = 12.0
    low: float = 0.65
    high: float = 1.12
    background: int = 35
    clip: float = 1.5
    tile: int = 64
    k: float = 0.40
    scale: float = 1.5
    window: int = 0
    area: int = 4
    opening: int = 1
    closing: int = 1
    color: str = "gray"
    limit: int = 1800

    def __post_init__(self):
        for v in (self.median, self.background, self.opening, self.closing):
            if v < 1 or v % 2 == 0:
                raise ValueError("Kernel sides must be positive and odd.")
        if self.window and (self.window < 3 or self.window % 2 == 0):
            raise ValueError("Window must be 0 (auto) or odd and >= 3.")
        if not (0 <= self.k <= 1 and self.scale > 0 and self.cutoff >= 0
                and self.tile >= 8 and self.clip >= 0 and self.area >= 1
                and self.sigma >= 0 and self.limit >= 32 and self.low > 0
                and self.high >= self.low and self.color in ('gray','value','lab')):
            raise ValueError("Invalid pipeline parameters. See README.md.")

def byte(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)

def read(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot decode image: {path}")
    return img

def gray_image(img, cfg):
    if img is None or img.dtype != np.uint8 or img.ndim not in (2, 3):
        raise ValueError("Expected an 8-bit grayscale or BGR image.")
    h, w = img.shape[:2]
    if min(h, w) < 3:
        raise ValueError("Input must be at least 3 by 3.")
    if max(h, w) > cfg.limit:
        f = cfg.limit / max(h, w)
        img = cv2.resize(img, (max(3,round(w*f)),max(3,round(h*f))),
                         interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        return img.copy()
    if cfg.color == "lab":
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:,:,0]
    if cfg.color == "value":
        return img.max(axis=2)
    return byte(img.astype(np.float32) @ np.array([.114,.587,.299],np.float32))

def homomorphic(a, cfg):
    """Log domain frequency gain. Reflection limits wraparound at the margins."""
    if not cfg.cutoff or np.ptp(a) == 0:
        return a.copy()
    p = 24
    z = np.log1p(np.pad(a.astype(np.float32), p, mode='reflect'))
    h,w = z.shape
    d2 = (fft.fftfreq(h)[:,None]**2 + fft.rfftfreq(w)[None,:]**2) * min(h,w)**2
    gain = cfg.high - (cfg.high-cfg.low)*np.exp(-d2/cfg.cutoff**2)
    # Restore the mean log intensity so the compressed DC term does not darken paper.
    gain[0,0] = 1
    out = fft.irfft2(fft.rfft2(z)*gain.astype('f'), s=z.shape)
    return byte(np.expm1(out[p:-p,p:-p]))

def flatten(a, size):
    """Square grayscale closing fills dark strokes before background division."""
    if size == 1:
        return a.copy(), a.copy()
    bright = ndi.maximum_filter(a, size=size)
    bg = ndi.minimum_filter(bright, size=size)
    return bg, byte(245.0*a.astype('f')/np.maximum(bg,1))

def clahe(a, size, clip):
    """Clip counts, distribute the surplus, then interpolate between tile centers."""
    if clip == 0 or np.ptp(a) == 0:
        return a.copy()
    h,w = a.shape
    padded = np.pad(a, ((0,-h%size),(0,-w%size)), mode='reflect')
    ny,nx = (s//size for s in padded.shape)
    tables = np.empty((ny,nx,256), dtype='f')
    cap = max(1, round(clip*size*size/256))
    for iy in range(ny):
        for ix in range(nx):
            tile = padded[iy*size:(iy+1)*size,ix*size:(ix+1)*size]
            hist = np.minimum(np.bincount(tile.ravel(),minlength=256),cap)
            base, left = divmod(int(tile.size-hist.sum()),256)
            hist += base
            if left:
                hist[np.arange(left)*256//left] += 1
            tables[iy,ix] = hist.cumsum()*(255/tile.size)
    def axis(n, count):
        pos = np.clip((np.arange(n,dtype='f')+.5)/size-.5,0,count-1)
        lo = pos.astype(np.int32)
        return lo, np.minimum(lo+1,count-1), (pos-lo).astype('f')
    x0,x1,u = axis(w,nx)
    y0,y1,v = axis(h,ny)
    def blend(y):
        return (1-u)*tables[y[:,None],x0,a] + u*tables[y[:,None],x1,a]
    return byte((1-v[:,None])*blend(y0) + v[:,None]*blend(y1))

def otsu(a):
    t,m = cv2.threshold(a,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    return int(t), m.astype(bool)

def adaptive(a):
    return cv2.adaptiveThreshold(a,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV,31,9).astype(bool)

def auto_window(a, scale):
    _,rough = otsu(a)
    labels,_ = ndi.label(rough, np.ones((3,3)))
    heights = []
    for r,c in ndi.find_objects(labels):
        h,w = r.stop-r.start,c.stop-c.start
        if 4 <= h <= min(100,a.shape[0]/4) and 2 <= w <= 4*h:
            heights.append(h)
    height = float(np.median(heights)) if heights else 12.0
    return int(np.clip(round(height*scale)|1, 15,101)),height,len(heights)

def local_stats(a, window):
    """Each rectangular sum takes four integral-image reads, even at borders."""
    x = np.pad(a.astype(np.float64), window//2, mode='reflect')
    def mean(b):
        s = np.pad(b.cumsum(0).cumsum(1), ((1,0),(1,0)))
        n = window
        return (s[n:,n:]-s[:-n,n:]-s[n:,:-n]+s[:-n,:-n])/(n*n)
    m = mean(x)
    return m,np.sqrt(np.maximum(0, mean(x*x)-m*m))

def sauvola(a, window, k):
    m,s = local_stats(a,window)
    threshold = m*(1+k*(s/128-1))
    return a < threshold, byte(threshold)

def cleanup(mask, cfg):
    for n,operation in [(cfg.opening,ndi.binary_opening),(cfg.closing,ndi.binary_closing)]:
        if n > 1:
            mask = operation(mask,structure=np.ones((n,n),bool))
    labels,count = ndi.label(mask,np.ones((3,3)))
    area = np.bincount(labels.ravel())
    keep = area >= cfg.area
    keep[0] = False
    final = keep[labels]
    return final,dict(components=int(keep.sum()), removed=int(count-keep.sum()),
                      ink_fraction=float(final.mean()),
                      mean_area=float(area[keep].mean()) if keep.any() else 0.)

def paper(mask):
    return (~mask).astype('uint8') * 255

def pipeline(img, cfg=Settings(), diagnostics=True):
    gray = gray_image(img,cfg)
    clean = ndi.median_filter(gray,size=cfg.median) if cfg.median>1 else gray
    if cfg.sigma:
        clean = byte(ndi.gaussian_filter(clean.astype('f'),cfg.sigma))
    corrected = homomorphic(clean,cfg)
    bg,flat = flatten(corrected,cfg.background)
    enhanced = clahe(flat,cfg.tile,cfg.clip)
    window,height,n = auto_window(enhanced,cfg.scale)
    window = cfg.window or window
    mask,threshold = sauvola(enhanced,window,cfg.k)
    final,info = cleanup(mask,cfg)
    info.update(window=window,median_height=height,candidates=n)
    stages = dict(gray=gray,median=clean,homomorphic=corrected,background=bg,
                  flat=flat,enhanced=enhanced,threshold=threshold,
                  raw=paper(mask),final=paper(final))
    if diagnostics:
        # Sobel is diagnostic only. An outline is not a filled text mask.
        gy,gx = [ndi.sobel(enhanced.astype('f'),axis=i) for i in (0,1)]
        stages['sobel'] = byte(np.hypot(gx,gy)/4)
        t,global_mask = otsu(gray)
        info['otsu_threshold'] = t
        stages.update(otsu=paper(global_mask),adaptive=paper(adaptive(gray)))
    return stages,info
