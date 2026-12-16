"""Create reproducible figures from the evaluation CSV files."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    out = Path('results')
    d = pd.read_csv(out/'metrics.csv').groupby(['case','method']).f1.mean().unstack()
    d = d.loc[['shadow','lamp','noise','motion','occlusion','clutter']]
    fig,ax = plt.subplots(figsize=(9,3.7))
    x = np.arange(len(d))
    for j,(key,color) in enumerate([('Otsu','#9caeb8'),('Adaptive','#d38235'),('Full','#00746b')]):
        ax.bar(x+(j-1)*.24,d[key],.22,label=key,color=color)
    ax.set_xticks(x,[s.capitalize() for s in d.index])
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=3,frameon=False)
    ax.set_ylabel('Mean ink F1')
    ax.set_ylim(0,1)
    ax.grid(axis='y',color='#dce5e4')
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    fig.tight_layout()
    fig.savefig(out/'conditions.png',dpi=200)
    plt.close(fig)
    df = pd.read_csv(out/'sensitivity.csv')
    d = df[df.parameter=='k'].groupby('value')[['f1','precision','recall']].mean()
    fig,ax = plt.subplots(figsize=(9,3.2))
    for key,color in [('f1','#00746b'),('precision','#d38235'),('recall','#25445e')]:
        ax.plot(d.index.astype(float),d[key],marker='o',lw=2,label=key.upper(),color=color)
    ax.legend(ncol=3,frameon=False,loc='lower right')
    ax.grid(axis='y',color='#dce5e4')
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_xticks(d.index.astype(float))
    ax.set_ylim(.33,1.03)
    ax.set_xlabel('Sauvola coefficient k')
    fig.tight_layout()
    fig.savefig(out/'threshold.png',dpi=200)
    plt.close(fig)

if __name__ == '__main__':
    main()
