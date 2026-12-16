"""Run tuning, held-out comparison, ablation, sensitivities and timing from project root."""
from dataclasses import replace,asdict
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from dataset import sample,CASES,scan
from pipeline import (Settings,pipeline,gray_image,otsu,adaptive,paper,
                      auto_window,sauvola,cleanup,local_stats)

OUT = Path('results')
def scores(pred,truth):
    tp = int(np.count_nonzero(pred & truth))
    fp = int(pred.sum())-tp
    fn = int(truth.sum())-tp
    err = (fp+fn)/truth.size
    return dict(precision=tp/(tp+fp) if tp+fp else float(not truth.any()),
                recall=tp/(tp+fn) if tp+fn else 1.,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.,
                iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                mask_psnr=-10*np.log10(err) if err else np.inf,fp=fp,fn=fn)

def quality(img,ref):
    mse = np.mean((img.astype(float)-ref)**2)
    return dict(mse=mse,psnr=10*np.log10(255**2/mse) if mse else np.inf,
                ssim=structural_similarity(img,ref,data_range=255))

def tune():
    # The first six documents alone determine the scale and k.
    records = []
    for i in range(6):
        a,_,gt = sample(i)
        enhanced = pipeline(a,Settings(),False)[0]['enhanced']
        for k,scale in product([.10,.16,.24,.32,.40],[1.5,2.5,3.5]):
            win,*_ = auto_window(enhanced,scale)
            mask,_ = sauvola(enhanced,win,k)
            result,_ = cleanup(mask,Settings())
            records.append(dict(id=i,k=k,scale=scale,window=win,**scores(result,gt)))
    frame = pd.DataFrame(records)
    frame.to_csv(OUT/'tuning.csv',index=False)
    best = frame.groupby(['k','scale']).f1.mean().idxmax()
    return replace(Settings(),k=float(best[0]),scale=float(best[1]))

def timed(fn):
    t = perf_counter()
    val = fn()
    return val, (perf_counter()-t)*1000

def save(name,img):
    path = Path('samples')/name
    path.parent.mkdir(exist_ok=True,parents=True)
    if not cv2.imwrite(str(path),img):
        raise OSError(path)

def main():
    OUT.mkdir(exist_ok=True)
    cfg = tune()
    print('Selected',cfg,flush=True)
    (OUT/'settings.json').write_text(json.dumps(asdict(cfg),indent=2)+'\n')
    rows,quality_rows,ablation,sensitivity,features = [],[],[],[],[]
    changes = {'no FFT':dict(cutoff=0),'no closing':dict(background=1),
               'no CLAHE':dict(clip=0),'no median':dict(median=1),
               'no area filter':dict(area=1),'fixed 31':dict(window=31),
               'Sauvola only':dict(median=1,cutoff=0,background=1,clip=0,area=1)}
    sweep = dict(median=[1,3,5],cutoff=[4.,12.,32.],clip=[0,1.5,3.],
                 k=[.10,.16,.24,.32,.4],scale=[1.5,2.5,3.5],
                 color=['gray','value','lab'],opening=[1,3],closing=[1,3])
    for i in range(6,24):
        a,ref,gt = sample(i)
        meta = dict(id=i,case=CASES[i%6])
        mp = gt.size/1e6
        (st,info),elapsed = timed(lambda:pipeline(a,cfg,False))
        features.append({**meta,**info})
        for method,func in [('Otsu',lambda:otsu(gray_image(a,cfg))[1]),
                            ('Adaptive',lambda:adaptive(gray_image(a,cfg)))]:
            pred,ms = timed(func)
            rows.append(dict(**meta,method=method,ms_mp=ms/mp,**scores(pred,gt)))
        original = dict(**meta,ms_mp=elapsed/mp,**scores(st['final']==0,gt))
        rows.append(dict(method='Full',**original))
        for key in ['gray','median','homomorphic','flat','enhanced']:
            quality_rows.append(dict(**meta,stage=key,**quality(st[key],ref)))
        cache = {cfg:original}
        def trial(mod):
            c = replace(cfg,**mod)
            if c not in cache:
                (views,_),ms = timed(lambda:pipeline(a,c,False))
                cache[c] = dict(**meta,ms_mp=ms/mp,**scores(views['final']==0,gt))
            return cache[c]
        for name,mod in changes.items():
            ablation.append(dict(variant=name,**trial(mod)))
        for key,options in sweep.items():
            for v in options:
                sensitivity.append(dict(parameter=key,value=v,**trial({key:v})))
        if 6<=i<=11:
            key = meta['case']
            save(key+'.png',a)
            save(key+'_truth.png',paper(gt))
            save(key+'_final.png',st['final'])
            if i==6:
                save('clean.png',ref)
                for label,view in pipeline(a,cfg)[0].items():
                    if label!='final':
                        save('stages/'+label+'.png',view)
        print('Finished',i,flush=True)
    for name,records in [('metrics',rows),('quality',quality_rows),('ablation',ablation),
                         ('sensitivity',sensitivity),('features',features)]:
        pd.DataFrame(records).to_csv(OUT/(name+'.csv'),index=False)
    summary = pd.DataFrame(rows).groupby('method').agg(
        {col:['mean','std'] for col in ('precision','recall','f1','iou','mask_psnr','ms_mp')})
    print(summary.T)
    summary.to_csv(OUT/'summary.csv')
    real = scan()
    save('scan.png',real)
    for key in ['final','adaptive','otsu']:
        save('scan_'+key+'.png',pipeline(real,cfg)[0][key])
    big = cv2.resize(sample(6)[0],(1200,833),interpolation=cv2.INTER_CUBIC)
    pipeline(big,cfg,False)
    speed = [timed(lambda:pipeline(big,cfg,False))[1] for _ in range(7)]
    pd.DataFrame({'milliseconds':speed}).to_csv(OUT/'timing.csv',index=False)
    print('Median ms, 999600 pixels',np.median(speed))

if __name__ == '__main__':
    main()
