#!/usr/bin/env python3
"""Redraw figure 13 by persistent object identity from the accepted atlas."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from run import ROOT, PROJECT, TASK

OUT = PROJECT / 'outputs/attention_reports' / TASK / 'figure13_revision'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    font = Path('/home/chs/tools/fonts/NotoSansCJKsc-Regular.otf')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':10, 'axes.unicode_minus':False, 'svg.fonttype':'path'})
    source = ROOT / 'summaries/full_atlas.npz'
    names_path = ROOT / 'metadata/metric_names.json'
    names = json.loads(names_path.read_text())
    with np.load(source, allow_pickle=False) as z:
        atlas = {k:z[f'mean_{i}'] for i,k in enumerate(z['keys'].tolist())}
        support = {k:z[f'n_{i}'] for i,k in enumerate(z['keys'].tolist())}
    panels = []
    figures = []
    groups = [
        ('13a_instruction_allocation', '图13a｜各条指令的关注量',
         [(f'T{i}:mass', f'指令{i}', i, 'text', i) for i in range(1,4)]),
        ('13b_image_allocation', '图13b｜各张图片的关注量',
         [(f'I{i}_{mod}:mass', ('原图' if i==0 else f'历史生成图{i}')+f' · {mod.upper()}',
           i+1, 'image', i) for i in range(3) for mod in ['vit','vae']])]
    for filename, title, rows in groups:
        fig, axes = plt.subplots(len(rows),3,figsize=(14,3.25*len(rows)+.5),layout='constrained')
        fig.suptitle(title+'\n同一行色标一致；颜色表示占全部注意力的百分比',fontsize=15)
        for row,(key,label,first,kind,identity) in enumerate(rows):
            values = {t:atlas[f't{t}__process'][...,names[str(t)].index(key)]*100 for t in range(first,4)}
            for t,a in values.items():
                assert a.shape==(30,36) and np.isfinite(a).all() and (a>=0).all()
                n = support[f't{t}__process'][...,names[str(t)].index(key)]
                assert np.all(n==(30 if t<3 else 28)), (key,t,np.unique(n))
                panels.append({'object':key,'turn':t,'sessions':30 if t<3 else 28,'min_percent':float(a.min()),'max_percent':float(a.max())})
            vmax=max(float(a.max()) for a in values.values())
            for col,t in enumerate(range(1,4)):
                ax=axes[row,col]
                role = ('当前指令' if t==identity else '历史指令') if kind=='text' and t>=first else ''
                ax.set_title(f'{label} · 第{t}轮'+(f'（{role}）' if role else ''),fontsize=11)
                if t<first:
                    ax.set_facecolor('#F3F4F6');ax.text(.5,.5,'尚未出现',ha='center',va='center',transform=ax.transAxes,color='#777',fontsize=15)
                    ax.set_xticks([]);ax.set_yticks([])
                    for s in ax.spines.values():s.set_visible(False)
                    continue
                im=ax.imshow(values[t].T,origin='lower',aspect='auto',cmap='YlGnBu',vmin=0,vmax=vmax)
                ax.set(xlabel='去噪步骤',ylabel='模型层')
                ax.set_xticks([0,9,19,29],['1','10','20','30']);ax.set_yticks([0,11,23,35],['1','12','24','36'])
            cb=fig.colorbar(im,ax=axes[row,:].tolist(),fraction=.018,pad=.015)
            cb.ax.set_title('%',fontsize=9)
        for ext in ['png','svg']:
            p=OUT/f'{filename}.{ext}'
            fig.savefig(p,dpi=190,bbox_inches='tight',pad_inches=.2)
            figures.append({'path':p.name,'sha256':digest(p)})
        plt.close(fig)
    assert len(panels)==18
    (OUT/'figure_manifest.json').write_text(json.dumps({'revision':'figure13_objects_v2','source_sha256':digest(source),
        'metric_names_sha256':digest(names_path),'script_sha256':digest(Path(__file__)),
        'aggregation':'16 heads mean within session, then available sessions equal (30/30/28); 30 steps x 36 layers',
        'panels':panels,'figures':figures},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'passed','panels':len(panels),'figures':len(figures),'output':str(OUT)}))

if __name__=='__main__':
    main()
