"""Bind final report, figures, scientific validation and durable source versions."""
import re,gzip
from run import *
def main():
 report=PROJECT/'outputs/attention_reports'/TASK
 science=json.loads((FULL/'validation/science.json').read_text());assert science['status']=='passed'
 base_complete=json.loads((BASE/'completion.json').read_text());assert sha(BASE/'artifact_manifest.json')==base_complete['artifact_manifest_sha256']
 for f in json.loads((BASE/'artifact_manifest.json').read_text())['files']:assert sha(BASE/f['path'])==f['sha256']
 figures=[]
 for sub,manifest,field in [('base','figure_manifest.json','figures'),('base','semantic_figure_manifest.json','figures'),('','figure_manifest.json','figures'),('figure13_revision','figure_manifest.json','figures'),('allocation_revision','manifest.json','files')]:
  root=report/sub;j=json.loads((root/manifest).read_text())
  for f in j[field]:
   p=root/f.get('path',f.get('name'));assert sha(p)==f['sha256'];figures.append(dict(path=str(p.relative_to(report)),sha256=sha(p)))
 assert len(figures)==65 and len({f['path'] for f in figures})==65
 html=(report/'allocation_revision/attention-allocation-3d.html').read_text();data=json.loads(html.split('<script type="application/json" id="av-data">')[1].split('</script>')[0]);ncells=0;errors=[]
 names=json.loads((ROOT/'metadata/metric_names.json').read_text())
 with np.load(ROOT/'summaries/full_atlas.npz') as z:
  ak=z['keys'].tolist()
  for t in [1,2,3]:
   d=data[str(t)];a=np.array(d['mass']);ncells+=a.size;assert a.shape==(2*t+3,36,30)
   keys=[f'T{i}:mass' for i in range(1,t+1)]+[f'I{i}_combined:mass' for i in range(t)]+['category_target_image:mass','category_context_other:mass','category_generation_markers:mass']
   raw=z[f'mean_{ak.index(f"t{t}__process")}'][...,[names[str(t)].index(k) for k in keys]].transpose(2,1,0)*100
   np.testing.assert_allclose(a,raw,atol=2e-5,rtol=1e-6)
   error=float(np.max(abs(a.sum(0)-100)));assert error<.005;errors.append(error)
 assert ncells==22680
 md=(report/'ImgEdit_attention分析结果.md').read_text();images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md);assert len(images)==32
 lookup={Path(f['path']).name for f in figures};assert all(Path(p).name in lookup for p in images)
 assert 'REVIEWED_FINDINGS' not in md and 'nan%' not in md and '32,400' not in md
 sources=[]
 for directory in ['imgedit_attention','imgedit_attention_stage0','imgedit_attention_full']:
  for p in sorted((PROJECT/'analysis'/directory).glob('*')):
   if p.is_file() and p.suffix in ['.py','.md','.json','.html']:sources.append(dict(path=str(p.relative_to(PROJECT)),sha256=sha(p)))
 generated=[]
 for root in [BASE,ROOT]:
  for p in sorted(root.rglob('*')):
   if p.is_file():generated.append(dict(path=str(p.relative_to(FULL)),sha256=sha(p),bytes=p.stat().st_size))
 atomic_json(FULL/'artifact_manifest.json',dict(task_id=TASK,files=generated))
 receipt=dict(status='passed',at=now(),task_id=TASK,sessions=30,turns=88,original_image_clusters=10,turn_support=[30,30,28],png_figures=32,svg_figures=32,interactive_html=1,report_figures=32,interactive_values=ncells,interactive_max_sum_errors_pp=errors,selected_cell_t3_step10_layer8_percent=np.array(data['3']['mass'])[:,7,9].tolist(),selected_cell_sum_percent=float(np.array(data['3']['mass'])[:,7,9].sum()),science_sha256=sha(FULL/'validation/science.json'),artifact_manifest_sha256=sha(FULL/'artifact_manifest.json'),report_sha256=sha(report/'ImgEdit_attention分析结果.md'),source_files=sources,figures=figures,visual_review='All 32 PNG figures inspected in contact sheets; no clipping or missing glyphs; scientific text corrected after comparison.',browser_review='In-app browser: rounds 1 and 3, actual/delta modes, step 30/layer36 and step10/layer8, object hiding verified; displayed totals 100.000%; no console errors.',resolved_execution_issue='First plot_base invocation used lance without matplotlib; resumed plot-only stages using existing edival-attention-figures environment. Original execution failure/log retained; no inference retry.')
 atomic_json(FULL/'validation/final_binding.json',receipt)
 atomic_json(FULL/'completion.json',dict(status='passed',task_id=TASK,sessions=30,turns=88,report_complete=True,validation_binding_sha256=sha(FULL/'validation/final_binding.json'),artifact_manifest_sha256=sha(FULL/'artifact_manifest.json'),at=now()))
 atomic_json(FULL/'execution_status.json',dict(status='complete',at=now(),completion_sha256=sha(FULL/'completion.json')))
 print(json.dumps({k:receipt[k] for k in ['status','sessions','turns','png_figures','interactive_values','selected_cell_sum_percent']}))
if __name__=='__main__':main()
