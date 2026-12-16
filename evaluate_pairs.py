"""Evaluate a folder of real images paired by filename stem with dark-ink masks."""
import argparse
from pathlib import Path
import cv2
import pandas as pd
from pipeline import pipeline,read,Settings
from evaluate import scores

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("masks",type=Path)
    p.add_argument("--out",type=Path,default=Path("external_results.csv"))
    args = p.parse_args()
    rows = []
    for f in sorted(args.inputs.iterdir()):
        if f.suffix.lower() not in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}:
            continue
        m = args.masks/(f.stem+".png")
        if not m.is_file():
            p.error(f"Missing {m}. Use matching file stems.")
        a = read(f)
        gt = cv2.imread(str(m),cv2.IMREAD_GRAYSCALE)
        if gt is None or gt.shape != a.shape[:2]:
            p.error(f"Mask size or format mismatch for {f}")
        stages,_ = pipeline(a,Settings(limit=max(32,*gt.shape)))
        for method in ['otsu','adaptive','final']:
            rows.append(dict(image=f.name,method=method,**scores(stages[method]==0,gt<128)))
    if not rows:
        p.error("No supported images found.")
    df = pd.DataFrame(rows)
    df.to_csv(args.out,index=False)
    print(df.groupby('method')[['precision','recall','f1','iou']].mean())

if __name__ == '__main__':
    main()
