"""Create a scientific summary figure from the frozen held-out replay."""
import json,pathlib,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parent.parent.parent/'outputs/clock-policy-heldout-20261206'
data=json.loads((ROOT/'timed-replay.json').read_text())
policies=['memoryless:low','memoryless:medium','history:low','history:medium','clock_only','clock_state','qwen_gated']
labels=['No memory\nLow','No memory\nMedium','History\nLow','History\nMedium','Clock\nonly','Clock +\nstate','Clock +\nQwen']

def values(tick,policy,seed=None):
    return [r['utility'] for row in data if row.get('tick')==tick and (seed is None or row.get('seed')==seed) for r in row['rows'] if r['policy']==policy]

fig,(ax,ax2)=plt.subplots(1,2,figsize=(13,5.1),gridspec_kw={'width_ratios':[1.65,1]},layout='constrained')
x=np.arange(len(policies));width=.36
for i,(tick,color) in enumerate([(1,'#3074a0'),(4,'#db8445')]):
    v=[statistics.mean(values(tick,p)) for p in policies]
    ax.bar(x+(i-.5)*width,v,width,label=f'{tick} s per turn',color=color)
ax.set_xticks(x,labels,fontsize=9);ax.set_ylabel('Mean replay utility (lanes gained)');ax.set_title('A  Held-out policy comparison',loc='left',fontweight='bold');ax.legend(frameon=False);ax.axhline(0,color='#777',lw=.7)
for i,(policy,marker,label) in enumerate([('clock_state','o','Clock + state'),('qwen_gated','s','Clock + Qwen')]):
    for j,(tick,color) in enumerate([(1,'#3074a0'),(4,'#db8445')]):
        delta=[statistics.mean(values(tick,policy,s))-statistics.mean(values(tick,'history:medium',s)) for s in (5,6,7)]
        ax2.scatter(np.arange(3)+(i-.5)*.18+(j-.5)*.07,delta,marker=marker,color=color,s=55,label=f'{label}, {tick}s')
ax2.axhline(0,color='#333',lw=.9,ls='--');ax2.set_xticks(range(3),['Seed 5','Seed 6','Seed 7']);ax2.set_ylabel('Mean utility difference vs history / medium');ax2.set_title('B  Results vary across seeds',loc='left',fontweight='bold');ax2.legend(frameon=False,fontsize=8,loc='best')
for a in (ax,ax2):a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
fig.suptitle('Partial-observation Freeway • 33 matched held-out snapshots',fontsize=15,fontweight='bold')
fig.savefig(ROOT/'heldout-comparison.png',dpi=200,bbox_inches='tight');fig.savefig(ROOT/'heldout-comparison.svg',bbox_inches='tight')
