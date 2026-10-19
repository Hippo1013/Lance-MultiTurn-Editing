#!/usr/bin/env python3
"""Session-level object allocation, marginal preference and joint preference plots."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from run import ROOT,PROJECT,TASK
OUT=PROJECT/'outputs/attention_reports'/TASK/'allocation_revision'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 font=Path('/home/chs/tools/fonts/NotoSansCJKsc-Regular.otf');font_manager.fontManager.addfont(str(font))
 plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':10,'axes.unicode_minus':False,'svg.fonttype':'path'})
 turns={};payload={};facts={};files=[];receipts=[]
 for t in [1,2,3]:
  keys=[f'T{i}:mass' for i in range(1,t+1)]+[f'I{i}_combined:mass' for i in range(t)]+['category_target_image:mass','category_context_other:mass','category_generation_markers:mass']
  labels=[f'指令{i}' for i in range(1,t+1)]+['原图']+[f'历史生成图{i}' for i in range(1,t)]+['当前生成图','其余上下文/图像标记','生成标记']
  rows=[]
  for path in sorted((ROOT/'arrays').glob(f'*/*/turn_{t}.npz')):
   with np.load(path,allow_pickle=False) as z:
    ns=z['names'].tolist();a=z['process'][...,[ns.index(k) for k in keys]].astype(float)
   assert a.shape==(30,36,len(keys)) and np.isfinite(a).all()
   rows.append(a);receipts.append({'path':str(path),'sha256':sha(path)})
  x=np.stack(rows);assert len(x)==(30 if t<3 else 28)
  err=float(np.max(np.abs(x.sum(-1)-1)));assert err<.005,err
  avg=x.mean(0);base=x.mean((1,2),keepdims=True);delta=x-base
  turns[t]=(labels,x,avg,delta)
  payload[str(t)]={'labels':labels,'mass':np.round(avg.transpose(2,1,0)*100,5).tolist(),'baseline':np.round(avg.mean((0,1))*100,5).tolist()}
  facts[str(t)]={'sessions':len(x),'max_conservation_error':err,'baseline_percent':dict(zip(labels,(avg.mean((0,1))*100).tolist()))}
 def save(fig,name):
  for ext in ['png','svg']:
   p=OUT/(name+'.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight',pad_inches=.2);files.append({'name':p.name,'sha256':sha(p)})
  plt.close(fig)
 for axis,title,name in [(1,'模型层','27_allocation_layers'),(2,'去噪步骤','28_allocation_steps')]:
  fig,axs=plt.subplots(2,3,figsize=(19,10),layout='constrained')
  mats=[turns[t][2].mean(axis=axis-1).T*100 for t in [1,2,3]]
  ds=[turns[t][3].mean(axis=axis).mean(0).T*100 for t in [1,2,3]]
  vm=max(a.max() for a in mats);dm=max(abs(a).max() for a in ds)
  for col,t in enumerate([1,2,3]):
   labels=turns[t][0]
   for row,a in enumerate([mats[col],ds[col]]):
    ax=axs[row,col];im=ax.imshow(a,aspect='auto',cmap='YlGnBu' if row==0 else 'RdBu_r',vmin=0 if row==0 else -dm,vmax=vm if row==0 else dm)
    ax.set_yticks(range(len(labels)),labels);n=a.shape[1];tick=[0,n//3,2*n//3,n-1];ax.set_xticks(tick,[i+1 for i in tick]);ax.set(xlabel=title,title=f'第{t}轮 · '+('实际份额' if row==0 else '相对本轮平均'))
    fig.colorbar(im,ax=ax,fraction=.025,pad=.02).ax.set_title('%' if row==0 else '百分点',fontsize=9)
  fig.suptitle(('图27｜对象与模型层的分配' if axis==1 else '图28｜对象与去噪步骤的分配')+'\n上排实际份额；下排相对各对象本轮平均的变化',fontsize=15);save(fig,name)
 palette={'指令1':'#8C6BB1','指令2':'#B28AC4','指令3':'#D0B8DF','原图':'#4292C6','历史生成图1':'#41AB5D','历史生成图2':'#A1D99B','当前生成图':'#DDA55C','其余上下文/图像标记':'#9EA7AD','生成标记':'#D4D8DB'}
 fig,axs=plt.subplots(3,1,figsize=(13,12),layout='constrained')
 for ax,t in zip(axs,[1,2,3]):
  labels,x,avg,delta=turns[t];a=avg.mean(1).T*100
  ax.stackplot(range(1,31),a,labels=labels,colors=[palette[l] for l in labels]);ax.set(xlim=(1,30),ylim=(0,100),xlabel='去噪步骤',ylabel='注意力份额（%）',title=f'第{t}轮');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
 fig.suptitle('图29｜去噪过程中的对象分配',fontsize=15);save(fig,'29_allocation_stack')
 # Pair proportions are calculated per session from head-mean masses, NOT means of per-head ratios.
 fig,axs=plt.subplots(4,3,figsize=(16,16),layout='constrained');pairfacts={}
 for col,t in enumerate([1,2,3]):
  labels,x,avg,delta=turns[t];text=x[...,:t].sum(-1);imgs=x[...,t:2*t].sum(-1)
  pairs=[(text,imgs,'全部指令 / 输入图片'),(x[...,:t-1].sum(-1),x[...,t-1],'历史指令 / 当前指令') if t>1 else None,(x[...,t+1],x[...,t+2],'历史图1 / 历史图2') if t==3 else None,(text+imgs,x[...,2*t],'指令及输入图片 / 当前生成图')]
  pairfacts[str(t)]=[]
  for row,pair in enumerate(pairs):
   ax=axs[row,col]
   if pair is None:ax.axis('off');ax.text(.5,.5,f'第{t}轮：比较对象尚未齐备',ha='center',transform=ax.transAxes);continue
   a,b,label=pair;den=a+b;baseline=a.mean((1,2))/den.mean((1,2));ratio=np.divide(a,den,out=np.full_like(a,np.nan),where=den>1e-6);diff=ratio-baseline[:,None,None];m=np.nanmean(diff,axis=0)*100
   valid=np.isfinite(diff).sum(0);pos=(diff>.01).sum(0)/len(x);neg=(diff<-.01).sum(0)/len(x);cover=np.maximum(pos,neg)
   im=ax.imshow(m.T,origin='lower',aspect='auto',cmap='RdBu_r',vmin=-100,vmax=100)
   if cover.min()<.8<cover.max():ax.contour((cover>=.8).T,levels=[.5],colors=['#343434'],linewidths=.65)
   ax.set(title=f'第{t}轮 · {label}',xlabel='去噪步骤',ylabel='模型层');ax.set_xticks([0,9,19,29],[1,10,20,30]);ax.set_yticks([0,11,23,35],[1,12,24,36]);fig.colorbar(im,ax=ax,fraction=.035,pad=.02).ax.set_title('百分点',fontsize=8)
   pairfacts[str(t)].append({'pair':label,'baseline_first_share_percent':float(baseline.mean()*100),'max_abs_delta_pp':float(abs(m).max()),'min_valid_sessions':int(valid.min()),'strong_consistency_position_fraction':float((cover>=.8).mean()),'min_pair_mass_percent':float(den.mean(0).min()*100),'max_pair_mass_percent':float(den.mean(0).max()*100)})
 fig.suptitle('图30｜步骤与层上的相对分配偏向\n红：比平时更偏向名称前者；蓝：更偏向后者；轮廓：至少80%会话同向偏移超过1个百分点',fontsize=14);save(fig,'30_joint_preference')
 # Pair total exposure, prevents interpreting tiny pair budgets as major attention shifts.
 fig,axs=plt.subplots(4,3,figsize=(16,16),layout='constrained')
 for col,t in enumerate([1,2,3]):
  labels,x,avg,delta=turns[t];text=avg[...,:t].sum(-1);imgs=avg[...,t:2*t].sum(-1)
  groups=[(text+imgs,'全部指令＋输入图片'),(text,'历史＋当前指令') if t>1 else None,(avg[...,t+1]+avg[...,t+2],'历史图1＋历史图2') if t==3 else None,(text+imgs+avg[...,2*t],'指令及输入图片＋当前生成图')]
  for row,g in enumerate(groups):
   ax=axs[row,col]
   if g is None:ax.axis('off');continue
   a,label=g;im=ax.imshow(a.T*100,origin='lower',aspect='auto',cmap='YlGnBu',vmin=0,vmax=100);ax.set(title=f'第{t}轮 · {label}',xlabel='去噪步骤',ylabel='模型层');ax.set_xticks([0,9,19,29],[1,10,20,30]);ax.set_yticks([0,11,23,35],[1,12,24,36]);fig.colorbar(im,ax=ax,fraction=.035,pad=.02).ax.set_title('%',fontsize=8)
 fig.suptitle('图31｜各组比较对象的合计关注量\n与图30逐格对应，颜色表示占全部注意力的比例',fontsize=14);save(fig,'31_pair_budget')
 template=Path(__file__).with_name('allocation_view.html');html=template.read_text().replace('__ALLOCATION_DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')));assert len(html.encode())<1000000
 (OUT/'attention-allocation-3d.html').write_text(html)
 files.append({'name':'attention-allocation-3d.html','sha256':sha(OUT/'attention-allocation-3d.html')})
 (OUT/'facts.json').write_text(json.dumps({'turns':facts,'pairs':pairfacts},ensure_ascii=False,indent=2))
 (OUT/'manifest.json').write_text(json.dumps({'source_files':receipts,'files':files,'script_sha256':sha(Path(__file__)),'template_sha256':sha(template),'status':'passed','n_sessions':30,'n_turns':88,'pair_method':'ratio of head-mean masses within each session and position; session pooled full-process baseline; valid denominator >1e-6; no significance claim'},ensure_ascii=False,indent=2))
 print(json.dumps({'status':'passed','figures':len(files),'output':str(OUT),'facts':pairfacts},ensure_ascii=False))
if __name__=='__main__':main()
