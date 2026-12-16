"""Run a new file from the command line and save all inspection views."""
import json
from dataclasses import asdict
from pathlib import Path
import argparse
import cv2
from pipeline import Settings, read, pipeline

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path,nargs="?",default=Path("samples/shadow.png"))
    p.add_argument("--out",type=Path,default=Path("demo_output"))
    for key,default in asdict(Settings()).items():
        p.add_argument("--"+key,type=type(default),default=default,help=f"default {default}")
    args = vars(p.parse_args())
    folder,image = args.pop("out"),args.pop("image")
    try:
        cfg = Settings(**args)
        stages,info = pipeline(read(image),cfg)
        folder.mkdir(exist_ok=True,parents=True)
        for name,view in stages.items():
            dest = folder/(name+".png")
            if dest.resolve() == image.resolve():
                raise ValueError("Choose a different output directory to protect the input.")
            if not cv2.imwrite(str(dest),view):
                raise OSError(f"Could not save {dest}")
        report = json.dumps(dict(settings=args,features=info),indent=2)
        (folder/"features.json").write_text(report+"\n")
        print(report, "\nSaved stages to",folder)
    except (ValueError,OSError,cv2.error) as exc:
        p.error(str(exc))

if __name__ == "__main__":
    main()
