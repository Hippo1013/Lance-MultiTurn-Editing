#!/usr/bin/env python3
"""Independent parsed JSON identity and supplement closure; no main imports."""
from __future__ import annotations
import csv
import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import socket
import subprocess
import tarfile
from pathlib import PurePosixPath

PROJECT=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
ROOT=PROJECT/'outputs/attention_analysis/edival_preintervention_20261013_v1_peer_audit'
MAIN=ROOT/'main_bundle_inputs/analysis'
SUP=ROOT/'supplement_inputs/peer_json_supplement'
SOURCE=PROJECT/'analysis/edival_attention_preintervention_audit'
SUP_SHA='0a33f68712a4eb144023a29edb2d6e097714ed270a2ff8266a4574676294260f'
SUP_MANIFEST_SHA='7d87f9a5d45f1d12008b83b59e3643a99102a762257ee7b9aff9bbf25ae24885'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok,msg):
    if not ok:raise ValueError(msg)


def reject_constant(value):raise ValueError('nonfinite JSON constant '+value)


def unique_object(pairs):
    d={}
    for k,v in pairs:
        require(k not in d,'duplicate JSON key '+k);d[k]=v
    return d


def decode(data):return json.loads(data,object_pairs_hook=unique_object,parse_constant=reject_constant)


def read(p):return decode(Path(p).read_bytes())


def emit(name,value):
    with (ROOT/name).open('x') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def field_diff(a,b,path='$'):
    """Recursive exact typed comparison, preserving list order and all fields."""
    if type(a) is not type(b):return [{'path':path,'kind':'type','local_type':type(a).__name__,'archive_type':type(b).__name__}]
    diffs=[]
    if isinstance(a,dict):
        for k in sorted(set(a)|set(b)):
            if k not in a or k not in b:diffs.append({'path':path+'.'+k,'kind':'missing_key','local_has':k in a,'archive_has':k in b})
            else:diffs.extend(field_diff(a[k],b[k],path+'.'+k))
    elif isinstance(a,list):
        if len(a)!=len(b):diffs.append({'path':path,'kind':'list_length','local_n':len(a),'archive_n':len(b)})
        for i,(x,y) in enumerate(zip(a,b)):diffs.extend(field_diff(x,y,f'{path}[{i}]'))
    elif a!=b:diffs.append({'path':path,'kind':'value','local':a,'archive':b})
    return diffs


def unicode_paths(obj,path='$'):
    result=[]
    if isinstance(obj,str):
        if any(ord(c)>127 for c in obj):result.append(path)
    elif isinstance(obj,dict):
        for k,v in obj.items():result.extend(unicode_paths(v,path+'.'+k))
    elif isinstance(obj,list):
        for i,v in enumerate(obj):result.extend(unicode_paths(v,f'{path}[{i}]'))
    return result


def load_rows(p):
    with gzip.open(p,'rt') as f:return [decode(line) for line in f]


def table(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))


def protect_prior():
    numeric=read(ROOT/'numerical_audit_receipt.json')
    require(numeric['numeric_checks_passed'] and numeric['status']=='awaiting_json_supplement','prior numerical audit not passed')
    inventory=read(ROOT/'numerical_audit_artifact_manifest.json')
    for row in inventory['files']:
        p=Path(row['path']);require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'prior audit artifact changed '+p.name)
    verification=read(ROOT/'main_bundle_verification.json')
    for row in verification['members']:
        p=ROOT/'main_bundle_inputs'/row['path'];require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'main artifact changed '+row['path'])
    require(sha(ROOT/'main_bundle.tar.gz')==numeric['main_bundle_sha256'],'main bundle transport binding')
    require(sha(MAIN/'artifact_manifest.json')==numeric['main_artifact_manifest_sha256'],'main manifest binding')
    require(sha(SOURCE/'peer_math.py')==numeric['frozen_peer_math_sha256'],'independent formula changed')
    return numeric


def supplement_guard(numeric):
    p=ROOT/'peer_json_supplement.tar.gz'
    require(p.stat().st_size==1300546 and sha(p)==SUP_SHA,'supplement transport byte/SHA mismatch')
    require(sha(SUP/'manifest.json')==SUP_MANIFEST_SHA,'supplement manifest SHA')
    manifest=read(SUP/'manifest.json');inventory={r['path']:r for r in manifest['files']}
    require(len(inventory)==len(manifest['files'])==61,'supplement inventory uniqueness')
    members=[]
    with tarfile.open(p,'r:gz') as archive:
        items=archive.getmembers();require(len(items)==len({m.name for m in items})==62,'supplement member uniqueness')
        require({m.name for m in items}=={'peer_json_supplement/'+s for s in inventory}|{'peer_json_supplement/manifest.json'},'supplement member coverage')
        for member in items:
            q=PurePosixPath(member.name)
            require(not q.is_absolute() and '..' not in q.parts and '\\' not in member.name and member.isfile() and not member.issym() and not member.islnk(),'unsafe supplement member')
            data=archive.extractfile(member).read();h=hashlib.sha256(data).hexdigest();rel=member.name[len('peer_json_supplement/'):]
            if rel in inventory:require(len(data)==inventory[rel]['bytes'] and h==inventory[rel]['sha256'],'supplement member hash '+rel)
            actual=SUP/rel;require(actual.resolve().is_relative_to(SUP.resolve()) and actual.stat().st_size==len(data) and sha(actual)==h,'extracted supplement binding '+rel)
            members.append({'member':member.name,'bytes':len(data),'sha256':h})
    require(manifest['primary_artifact_manifest_sha256']==numeric['main_artifact_manifest_sha256'] and manifest['primary_audit_bundle_sha256']==numeric['main_bundle_sha256'],'supplement/main binding')
    require(manifest['source_manifest_sha256']==sha(SUP/'metadata/source_manifest.jsonl.gz')==sha(MAIN/'provenance/v2_source_manifest.jsonl.gz'),'supplement source manifest unchanged')
    for supplemental,main in [('metadata/frozen_selection.json','metadata/frozen_selection.json'),('metadata/frozen_candidates.csv','tables/candidates.csv'),('metadata/frozen_candidates.json','metadata/candidates.json'),('metadata/extended_design.json','provenance/inherited_design.json')]:
        require(sha(SUP/supplemental)==sha(MAIN/main),'supplement protected data differs '+supplemental)
    emit('supplement_verification.json',{'passed':True,'bundle_bytes':p.stat().st_size,'bundle_sha256':SUP_SHA,'manifest_sha256':SUP_MANIFEST_SHA,'safe_members':62,'hashed_inventory_members':61,'members':members,'main_numeric_and_freeze_inputs_unchanged':True})
    return manifest


def archived_version_bindings():
    acceptance=read(SUP/'metadata/semantic_local_acceptance.json');completion=read(SUP/'metadata/semantic_completion.json')
    candidate_path=SUP/'metadata/semantic_candidate_manifest.json';final_path=SUP/'metadata/semantic_artifact_manifest.json'
    require(acceptance['status']=='passed' and completion['status']=='passed','historical semantic acceptance')
    require(acceptance['artifact_manifest_sha256']==completion['artifact_manifest_sha256']==sha(final_path),'historical final manifest binding')
    require(acceptance['candidate_manifest_sha256']==completion['independently_validated_candidate_sha256']==sha(candidate_path),'historical candidate manifest binding')
    inherited=read(MAIN/'provenance/inherited_design.json');require(sha(SUP/'metadata/semantic_local_acceptance.json')==inherited['source_acceptance_sha256'],'inherited design historical acceptance')
    local_accept=PROJECT/'outputs/attention_analysis/edival_semantic_20261009_v2/local_acceptance.json'
    local_collection=PROJECT/'outputs/attention_recollection/edival_semantic_20261009_v2/validation/recollection_independent_completion.json'
    local=read(local_accept);require(sha(local_accept)==acceptance['peer_local_acceptance_sha256']==acceptance['peer_evidence']['local_acceptance_sha256'],'prior local acceptance byte binding')
    require(local['collection_validation_sha256']==acceptance['peer_evidence']['collection_validation_sha256']==sha(local_collection),'prior local collection validation byte binding')
    version=read(SUP/'evidence/version_binding.json');require(version['peer_prior_collection_validation_sha256']==sha(local_collection),'version evidence/local validation binding')
    require(sha(SUP/'evidence/collection_local_validation.json')==acceptance['collection_validation_sha256'],'archive collector acceptance binding')
    collector=read(SUP/'evidence/collection_local_validation.json');worker_sha=sha(SUP/'evidence/collection_source/recollect_edival_attention.py')
    require(worker_sha==acceptance['rendering_scripts_sha256']['recollect_edival_attention.py'],'archived production writer source hash')
    for shard in ('full_gpu0','full_gpu1'):
        p=SUP/f'evidence/collection_{shard}_completion.json';j=read(p)
        require(sha(p)==collector['completion_sha256'][shard] and j['worker_script_sha256']==worker_sha,'archived collection completion/writer binding')
    cm={r['path']:r for r in read(candidate_path)['files']};fm={r['path']:r for r in read(final_path)['files']}
    for name in ('common.py','pipeline.py'):
        p=SUP/'evidence/semantic_source'/name
        matching=[r for path,r in fm.items() if path.endswith('/analysis_source/'+name)]
        require(len(matching)==1 and matching[0]['sha256']==sha(p),'archived semantic writer source binding '+name)
    return acceptance,cm,fm,read(local_collection)


def compare_jsons(manifest):
    acceptance,cm,fm,collection=archived_version_bindings()
    source={r['source_id']:r for r in load_rows(SUP/'metadata/source_manifest.jsonl.gz')}
    issues=read(ROOT/'source_binding_issues.json')['mismatches'];old={r['source_id']:r for r in issues}
    supplied=manifest['JSON_identity_rows'];require(len(supplied)==24 and {r['source_id'] for r in supplied}==set(old),'exact 24 previously unresolved identities')
    selected=load_rows(SUP/'metadata/selected_source_records.jsonl.gz');require({r['source_id'] for r in selected}==set(old),'selected source record coverage')
    require(all(r==source[r['source_id']] for r in selected),'selected records identical to full source manifest')
    local_records={(r['session_id'],r['turn']):r for r in collection['records']};details=[];all_diffs=[]
    for row in supplied:
        sid=row['source_id'];src=source[sid];t=src['generation_turn'];local_path=Path(src['original_path']).with_name(f'turn_{t}.json');archive_path=SUP/row['supplement_path']
        require(local_path.resolve().is_relative_to((PROJECT/'outputs/attention_recollection/edival_semantic_20261009_v2').resolve()),'local source path scope')
        local_bytes=local_path.read_bytes();archive_bytes=archive_path.read_bytes();lh=hashlib.sha256(local_bytes).hexdigest();ah=hashlib.sha256(archive_bytes).hexdigest()
        require(ah==src['json_sha256']==row['declared_json_sha256']==row['actual_archive_sha256'] and lh==old[sid]['actual_local_sha256'],'both original JSON hashes retained')
        require(lh==local_records[(src['session_id'],t)]['receipt_sha256'],'local JSON earlier collection record')
        path='metadata/peer_turns/'+sid+'.json'
        require(cm[path]['sha256']==fm[path]['sha256']==ah and cm[path]['bytes']==fm[path]['bytes']==len(archive_bytes),'old archived candidate/final JSON identity')
        original_receipt=SUP/'evidence/first_generation_receipts'/(src['session_id'].replace('/','__')+'.json')
        require(sha(original_receipt)==src['receipt_sha256']==row['original_generation_receipt_sha256'],'first-generation receipt chain')
        a=decode(local_bytes);b=decode(archive_bytes);diffs=field_diff(a,b);hc_a=canonical(a);hc_b=canonical(b)
        ascii_bytes=(json.dumps(b,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode('utf-8')
        utf8_bytes=(json.dumps(b,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
        declared_semantic=hashlib.sha256(json.dumps(b,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        require(declared_semantic==row['parsed_value_sha256'],'supplement declared parsed hash schema')
        require(hashlib.sha256(ascii_bytes).hexdigest()==row['reconstructed_ascii_serialization_sha256'],'ASCII hypothesis hash independently recomputed')
        require(a['session_id']==src['session_id'] and a['turn']==t and a['input_hashes']==src['input_hashes'] and a['output_hash']==src['output_hash'],'parsed generation identity')
        require(a['session_fingerprint']==src['session_fingerprint'],'parsed session fingerprint')
        require(a['backend']['protocol']==src['input_protocol']=='lance-history-chat-v1' and a['backend']['attention']['version']==src['attention_version']=='target-token-region-stats-v2','parsed protocol/version')
        require(a['backend']['attention']['sha256']==src['sha256'] and a['original_attention_sha256']==src['source_original_attention_sha256'] and a['original_turn_json_sha256']==src['source_original_turn_json_sha256'],'parsed attention/source links')
        require(a['runtime_manifest_sha256']==collection['runtime_manifest_sha256'] and a['runtime_sources']==collection['runtime_sources'],'parsed accepted runtime identities')
        require(a['recollection_settings']['model_revision']==a['source_model_settings']['model_revision']==src['model_revision'],'parsed model/settings revision')
        traces={key:canonical(a['backend'][key]) for key in ('positive_trace','negative_trace','cache_identity_audit','attention')}
        entry={'source_id':sid,'local_path':str(local_path),'archive_path':str(archive_path),'original_local_sha256':lh,'declared_archive_sha256':ah,'local_bytes':len(local_bytes),'archive_bytes':len(archive_bytes),
            'parsed_objects_equal_typed':not diffs,'canonical_format':'sorted keys, UTF-8, compact separators, finite JSON','local_canonical_sha256':hc_a,'archive_canonical_sha256':hc_b,
            'actual_local_bytes_equal_ASCII_reconstruction':local_bytes==ascii_bytes,'actual_archive_bytes_equal_UTF8_reconstruction':archive_bytes==utf8_bytes,
            'classification':'serialization_only_ASCII_escape_vs_UTF8' if not diffs and local_bytes==ascii_bytes and archive_bytes==utf8_bytes else 'unresolved',
            'all_true_field_differences':diffs,'nonASCII_string_field_paths':unicode_paths(a),'trace_identity_semantic_hashes':traces,
            'checks':{'protocol_RGB_history':True,'token_cache_query_traces_full_recursive_comparison':not diffs,'attention_source_SHA':True,'runtime_model_settings_full_recursive_comparison':not diffs,'old_candidate_and_final_archive':True}}
        details.append(entry);all_diffs.extend([{'source_id':sid,**d} for d in diffs])
    passed=all(r['classification']=='serialization_only_ASCII_escape_vs_UTF8' and r['local_canonical_sha256']==r['archive_canonical_sha256'] for r in details)
    emit('JSON_SUPPLEMENT_COMPARISON.json',{'status':'passed' if passed else 'failed','files':24,'parsed_objects_equal':sum(r['parsed_objects_equal_typed'] for r in details),'serialization_only_count':sum(r['classification']=='serialization_only_ASCII_escape_vs_UTF8' for r in details),
        'true_field_differences':all_diffs,'details':details,'old_source_manifest_modified':False,'both_original_byte_hashes_retained':True,'supplement_manifest_sha256':SUP_MANIFEST_SHA,'supplement_bundle_sha256':SUP_SHA})
    require(passed and not all_diffs,'JSON real field or serialization mismatch')
    return {'files':24,'semantic_equal':24,'true_field_differences':0,'classification':'serialization only: ensure_ascii=True versus ensure_ascii=False; both actual byte sequences reproduced exactly','old_archive_and_local_acceptance_chains_passed':True}


def representative_table():
    main=table(MAIN/'tables/candidates.csv');sup=table(SUP/'representative_source_rows.csv');require(len(sup)==7,'representative exact seven rows')
    keys=lambda r:(r['turn'],r['object'],r['selection_basis'],r['selection_rank'])
    by={keys(r):r for r in main}
    expected=[('3',o,'absolute_mass','1') for o in ('T1','T2','T3','I0','I1','I2')]+[('3','T1','enrichment','1')]
    require([keys(r) for r in sup]==expected,'representative fixed selection identities/order')
    for row in sup:require(row==by[keys(row)],'representative exact source row '+str(keys(row)))
    md=(SUP/'representative_heads.md').read_text();text_rows=[line.strip() for line in md.splitlines() if line.startswith('| ') and not line.startswith('| 对象') and not line.startswith('| ---')]
    require(len(text_rows)==7,'representative Markdown rows')
    labels={'T1':'指令1（T1）','T2':'指令2（T2）','T3':'指令3（T3）','I0':'原图（I0）','I1':'历史生成图1（I1）','I2':'历史生成图2（I2）'}
    comparisons=[]
    for row,line in zip(sup,text_rows):
        label=labels[row['object']]+('（相对偏好例）' if row['selection_basis']=='enrichment' else '')
        basis='平均E，冻结第1名' if row['selection_basis']=='enrichment' else '平均absolute mass，冻结第1名'
        fields=['confirmation_mean_mass','confirmation_mean_E','confirmation_mass_top4_frequency','confirmation_E_top4_frequency','confirmation_E_gt1_fraction']
        values=[float(row[k])*(1 if k=='confirmation_mean_E' else 100) for k in fields]
        formatted=[f'{v:.4f}' for v in values];count=row['confirmation_mass_n_valid']+'/'+row['confirmation_E_n_valid']
        expected_line='| '+' | '.join([label,f'L{row["layer"]}/H{row["head"]}',basis,*formatted,count])+' |'
        require(line==expected_line,'representative formatted row differs '+str(keys(row)))
        errors={k:abs(v-float(s)) for k,v,s in zip(fields,values,formatted)}
        require(all(v<=.000050000001 for v in errors.values()),'display rounding threshold')
        comparisons.append({'key':list(keys(row)),'layer':int(row['layer']),'head':int(row['head']),'full_precision_source_equals_main':True,'formatted_row_equals_main_values':True,'display_abs_errors':errors})
    require(sha(MAIN/'tables/candidates.csv') in md and read(MAIN/'metadata/design.json')['selection_sha256'] in md,'representative prose source/freeze hashes')
    emit('REPRESENTATIVE_HEAD_TABLE_CHECK.json',{'status':'passed','rows':7,'source_values_max_difference':0,'format_decimal_places':4,'display_rounding_max_error':max(v for row in comparisons for v in row['display_abs_errors'].values()),'display_rounding_threshold':.00005,'rows_checked':comparisons,'candidates_sha256':sha(MAIN/'tables/candidates.csv'),'Markdown_sha256':sha(SUP/'representative_heads.md')})
    return {'rows':7,'exact_source_difference':0,'all_formatted_values_match':True}


def resource_snapshot():
    def command(args):
        c=subprocess.run(args,text=True,capture_output=True);return {'returncode':c.returncode,'stdout':c.stdout,'stderr':c.stderr}
    return {'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hostname':socket.gethostname(),'processes':command(['ps','-eo','pid,ppid,stat,etime,pcpu,args']),
            'gpu':command(['nvidia-smi','--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv'])}


def close(numeric,json_result,heads,start):
    end=resource_snapshot();preserved={}
    for role in ('llamafactory_burn.sh 0','llamafactory_burn.sh 1','llamafactory_monitor_A800_1.sh'):
        def pids(text):return [r.split()[0] for r in text.splitlines() if len(r.split(None,5))==6 and r.split(None,5)[5].startswith('bash ') and role in r]
        a,b=pids(start['processes']['stdout']),pids(end['processes']['stdout']);require(a and set(a).issubset(b),'other task wrapper changed '+role)
        preserved[role]={'start_PIDs':a,'end_PIDs':b,'preserved':True}
    end.update(preserved_task_wrappers=preserved,CPU_only=True,GPU_process_management_actions=0,scratch_created=False,scratch_remaining=[],no_background_services_or_transfers_started=True)
    emit('final_audit_environment_end.json',end)
    raw=numeric['raw_comparison'];require(raw['violations']==0 and raw['mask_changes']=={'p':0,'E':0},'raw numerical boundary changes unresolved')
    require(numeric['head_table_max_error']==0 and numeric['candidate_identity_changes']==0 and numeric['full_saved_mask_differences']==0,'head/selection audit unresolved')
    report=f'''# a800_1 最终独立审计验收

结论：**passed**。全量数字审计和24轮JSON来源差异核验均通过，未决项为空。

完整覆盖572会话、1716唯一轮键、570原图组；有效官方IF为1716轮，成功948、失败768，分轮成功/失败354/218、307/265、287/285。来源版本为target-token-region-stats-v2，正式评分协议为edival-official-multipass-v1。原生成RGB身份、历史链、session/run指纹、官方stage input identity及source SHA与正式12028文件输入清单、官方验收证据交叉绑定一致。2288张原图/输出图的实际物理读取与原评分stage/result字节读取是0号归档执行证据，不冒称1号本次重读；1号准备阶段实际核对879张本机recollection输出RGB。

本机293会话879轮从原始grouped统计自主复算，均与主包绑定比较。细粒度正文token与ViT/VAE区域检查只覆盖预先固定会话1/5/85的9轮，不冒称全量细粒度复算。独立公式源码保持预冻结SHA不变，未调用主执行或计算函数。

原件FP64与既有FP32步骤均值提升运算的实测最大误差及阈值：

| 项目 | 实测最大绝对误差 | 使用阈值 |
| --- | ---: | ---: |
| m/head mass | 2.9802322387695312e-08 | 6e-08 |
| scalar mass | 5.551115123125783e-17 | 1e-12 |
| 文本scalar per_token | 0 | 1e-12 |
| p | 2.5686690330317674e-08 | 1e-06 |
| E | 1.894338231522852e-05 | 2e-05 |
| b（实际存在对象） | 1.4066245501709318e-08 | 1e-06 |
| D | 4.371213435661048e-08 | 5e-07 |

相关分母D、sum_head(D)、b小于或等于1e-6均mask。p/E有效mask变化为0，没有阈值分界改变。相同fractional Top4规则下，原件与FP32保存均值造成的排名credit变化也为0。准备阶段stable-index并列规则与本次正式fractional规则分别保留：两种规则在本机分片改变mass credit 6格、E credit 3857格，这是公开的规则差异，不是FP32造成的排名变化。主包全部保存p/b/E和fractional credit自主重算结果一致。

31104行head表=3种cohort视图×3轮×6对象×576固定头；all视图6912存在行、3456结构缺席行。会话等权、文本实际长度分母、频率有效n、并列第4位分摊、E>1严格比较、低质量与零质量计数全部核对。实际存在对象无效E记录672、真实零mass记录88748。6912行ViT/VAE组件表及96条候选表全部核对，数值最大差0。96条候选对应95个唯一turn/object/head身份，名单按探索mass/E各选四个，具体身份和探索分数以及固定身份的确认/all统计吻合，未按确认更换。冻结输入序列/字节SHA和主执行冻结先于确认读取的事件证据一致。

按提供的同序列draws独立复算2000次570原图组bootstrap，并重建排序group映射、PCG64随机序列和bincount权重。同一次抽组用于成功/失败/差值和三轮，重复原图会话分别等权保留；另用一次实际展开会话索引验证重复组权重。18条存在outcome记录、9条结构缺席及各均值/差值/文本per_token均吻合，差值区间最大误差{numeric['bootstrap_max_error_pp']:.17g}百分点（阈值1e-10）。正文表、共享facts和图表输入数值hash一致。补充代表性固定头7行中文表所有精确源值和显示格式与主candidates.csv一致，精确值差0，显示仅四位小数舍入。

24对observed/peer JSON进行了严格类型递归比较、全部dict/list/数值/字符串检查和canonical语义hash比较。真实字段差异为0，全部解析对象与canonical语义hash相同。用相同解析对象在内存中重建ensure_ascii=True与False两种写法，分别逐字节重现本机observed和声明归档文件。差异仅Unicode转义与UTF-8序列化，不是protocol、input/output RGB、历史、token/cache/query trace、attention来源SHA、runtime或model/settings变化。每件保留两套真实SHA、canonical SHA、全部Unicode字段路径和历史验收链；未重写任何原件或旧manifest。旧candidate/final归档和本机collection/local acceptance链全部绑定通过。

缺席b字段的存储例外已明确：主包结构缺席b存0，peer为NaN（全量123552、peer63288个layer-object槽）；present=False、缺席m/scalar/p/E及比例mask一致。实际对象b仍逐项核对。这是中间数组存储说明的补充，不是把未出现对象当真实零关注，不改变估计量；原数据字典笼统的缺席NaN表述由本回执明确补充，旧字典和主manifest保持原SHA。

科学边界：既有全量描述曾被查看，只称跨组稳定性复核，不称未见数据独立科学确认。注意力/IF关联不证明因果、历史保持、记忆头或干预格子筛选。所有实验原件、派生数值和详细证据留服务器，没有回传。

绑定：

- 主artifact_manifest：{numeric['main_artifact_manifest_sha256']}
- 主bundle：{numeric['main_bundle_sha256']}
- frozen selection：{numeric['frozen_selection_sha256']}
- final inputs：{numeric['final_inputs_sha256']}
- supplement bundle：{SUP_SHA}
- supplement manifest：{SUP_MANIFEST_SHA}
- 冻结独立peer_math：{numeric['frozen_peer_math_sha256']}
- 独立数字审计实现：{numeric['peer_bundle_audit_source_sha256']}
- 独立来源收尾实现：{sha(__file__)}

资源与清理：全CPU单线程，未重跑模型/推理/评分/attention，无GPU/他人进程管理动作，burn0/burn1/monitor原wrapper PID保持；本阶段无scratch创建或残留，无新后台自动化/服务/传输/备份，无commit/push。历史阶段停止的仅为自己的CPU审计读取进程，失败与差异证据保留，旧pending回执作为历史记录不改写，由此最终回执明确关闭。
'''
    with (ROOT/'FINAL_AUDIT_REPORT.md').open('x') as f:f.write(report)
    checks=['supplement_verification.json','JSON_SUPPLEMENT_COMPARISON.json','REPRESENTATIVE_HEAD_TABLE_CHECK.json','final_audit_environment_start.json','final_audit_environment_end.json','FINAL_AUDIT_REPORT.md','numerical_audit_receipt.json','numerical_audit_artifact_manifest.json']
    evidence={name:sha(ROOT/name) for name in checks}
    receipt={'status':'passed','role':'a800_1_independent_auditor','hostname':socket.gethostname(),'at':end['at'],'unresolved':[],
        'coverage':numeric['coverage'],'IF_success_failure':numeric['IF_success_failure'],'JSON_source_reconciliation':json_result,'representative_head_table':heads,
        'maximum_errors':raw['maximum_errors'],'head_table_max_error':0,'candidate_identity_changes':0,'bootstrap_max_error_pp':numeric['bootstrap_max_error_pp'],'bootstrap_threshold_pp':1e-10,
        'denominator_threshold':1e-6,'full_saved_mask_differences':0,'raw_FP32_validmask_changes':raw['mask_changes'],'raw_FP32_fractional_rank_changes':raw['raw_rank_changes'],
        'preparation_vs_formal_tie_rule_credit_changes':{'mass':6,'E':3857},'structural_absence_b_exception':{'main_value':0,'peer_value':'NaN','full_slots':123552,'peer_slots':63288,'valid_ratio_mask_change':False,'interpretation':'explicit intermediate storage exception; missing object is excluded; original dictionary and manifest not altered'},
        'bindings':{'main_artifact_manifest_sha256':numeric['main_artifact_manifest_sha256'],'main_bundle_sha256':numeric['main_bundle_sha256'],'frozen_selection_sha256':numeric['frozen_selection_sha256'],'final_inputs_sha256':numeric['final_inputs_sha256'],'supplement_bundle_sha256':SUP_SHA,'supplement_manifest_sha256':SUP_MANIFEST_SHA},
        'independent_implementation_sha256':{p.name:sha(p) for p in sorted(SOURCE.glob('*.py'))},'evidence_sha256':evidence,'resource_terminal_evidence':end,
        'cleanup':{'scratch_created':False,'scratch_remaining':[],'new_background_automation':False,'new_backup':False,'commit_or_push':False,'experimental_data_transferred_off_server':False},
        'audit_scope_limit':'2288 physical original PNG and raw official scoring stage/result reads are main archive-executor evidence; peer rehashed and compared local 879 v2 inputs in preparation. Unseen-data scientific validation and causal/history-preservation/memory-head/intervention-screening claims are not made.',
        'historical_pending_receipts_preserved':True}
    emit('final_receipt.json',receipt)
    with (ROOT/'final_receipt.sha256').open('x') as f:f.write(sha(ROOT/'final_receipt.json')+'  final_receipt.json\n')
    print(json.dumps({'status':'passed','JSON_semantic_equal':24,'true_field_differences':0,'representative_rows_matched':7,'final_receipt_sha256':sha(ROOT/'final_receipt.json'),'report_sha256':sha(ROOT/'FINAL_AUDIT_REPORT.md')},ensure_ascii=False))


def main():
    require(socket.gethostname()=='aibox-r7df77faf487-f8c468557-b9c9s','target host')
    require(not (ROOT/'final_receipt.json').exists(),'final receipt already exists; do not overwrite')
    start=resource_snapshot();emit('final_audit_environment_start.json',start)
    numeric=protect_prior();manifest=supplement_guard(numeric)
    json_result=compare_jsons(manifest);print('24 JSON pairs: no true field differences; both actual serialization forms reproduced',flush=True)
    heads=representative_table();print('7 representative fixed-head display rows match main candidates exactly',flush=True)
    close(numeric,json_result,heads,start)


if __name__=='__main__':main()
