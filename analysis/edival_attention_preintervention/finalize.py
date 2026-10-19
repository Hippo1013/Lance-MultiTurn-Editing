#!/usr/bin/env python3
"""Final SHA binding, persistent audit bundle and resource evidence."""
import argparse, gzip, re, shutil, tarfile
from common import *
from run import snapshot

def dictionary():
    write(ROOT/'metadata/data_dictionary.json',dict(
      task_id=TASK,missing='CSV empty and JSON null; NPZ NaN. Structural absence has present=False and not_yet_present, not a failed IF.',
      indexing='NPZ rows sorted lexicographic session_id, then turn; reports/head tables use layer 1..36 and head 1..16; array indices 0..35/0..15.',
      arrays={
        'session_head_inputs.npz':{
          'coverage':'ALL 572 sessions / 1716 turns, including executor_1 all 293 sessions / 879 turns',
          'row_axes':['session-turn','layer=36','head=16','object=6'],
          'session_ids':'1716 strings; repeated across turns, unique with turn',
          'turn':'1716 integer, generation round 1,2,3',
          'objects':OBJECTS,'cluster':'1716 original RGB SHA strings, 570 unique',
          'split':'inherited exploration / confirmation, RGB clusters do not cross split',
          'producer':'a800_0 or a800_1; producer metadata, not current hostname gate',
          'source_sha256':'1716 real original v2 NPZ full file SHA256, verified by prior accepted archive; nine local originals rehashed now',
          'derived_sha256':'1716 accepted extended turn NPZ SHA256, all rehashed now',
          'original_source_paths':'1716 producer-local paths, do not imply availability on archive host',
          'output_rgb_sha256':'1716 output RGB identity, original pixels actually checked now',
          'token_counts':'[1716,6] actual body token counts for T; 1600 spatial tokens for each present whole I; absent=0',
          'present':'[1716,6] structural presence mask; independent from IF validity',
          'IF':'[1716] official 0/1, excluded placeholder=-1 (none in accepted task)',
          'scalar':'[1716,6] accepted FP64 mean of all 30*36*16 positions; absent NaN',
          'm':'[1716,36,16,6] accepted step-mean FP32 whole-object mass promoted to FP64; excludes role/separator/image markers',
          'image_components':'[1716,36,16,3,2], I0/I1/I2 then vit/vae; step-mean mass, NaN when absent; FP32 combination rounding tolerance 6e-8',
          'D':'[1716,36,16] sum of present T/I objects only; no target, context, markers',
          'p':'same shape as m; m/D per session, then used for equal-session mean',
          'b':'[1716,36,6] sum_h m/sum_h D per session-layer-object',
          'E':'same shape as m; p/b per session, then used for equal-session mean',
          'p_valid':'same shape as m; finite m and D>1e-6',
          'E_valid':'same shape as m; p_valid, layer sumD>1e-6 and b>1e-6; real zero m yields valid E=0 when denominators pass',
          'frozen_sha256':'scalar SHA of frozen_selection.json',
          'input_version':'target-token-region-stats-v2'},
        'bootstrap_draws.npz':{'clusters':'sorted 570 RGB SHA strings','draw_indices':'[2000,570], numpy.default_rng(20261013).integers(0,570)',
             'weights':'[2000,570] bincount of each draw; same weights for both IF groups/all turns; duplicate sessions inherit same group weight',
             'estimator':'sum_g weight_g*sum_session scalar / sum_g weight_g*n_sessions within each IF/turn; percentile 2.5/97.5 of success-minus-failure'},
        'stability_inputs.npz':{'mass_top4_credit':'[1716,36,16,6] FP32 fractional membership at within-session-layer rank4 boundary',
             'E_top4_credit':'same; finite positive E only', 'mass_eligible':'finite positive m','E_rank_eligible':'valid positive E and positive m'}},
      tables={
        'pairing.csv.gz':'1716 rows; manifest/receipt/protocol/run/session/RGB/history/source/score SHA identities, cluster/split/edit_type/IF/status/null_reason',
        'pairing_exclusions.csv':'same fields, excludes missing/invalid/pending/mismatch; 0 rows plus header in this accepted task',
        'object_presence.csv.gz':'10296 rows, 1716*6; token_count null if not_yet_present',
        'outcome.csv':{'rows':27,'present_rows':18,'structural_absence_rows':9,
            'n_success,n_failure':'equal session counts per turn and IF, object must exist',
            'mean_success,mean_failure':'raw attention share; per_token is divided inside session by actual body token count',
            'difference':'raw success-minus-failure share or share/token',
            'difference_pp,ci95_low_pp,ci95_high_pp':'raw difference *100; percentage points, or percentage points/token',
            'mean_token_count_success,failure':'length description only, not estimator denominators',
            'bootstrap_valid_reps':'draws with both groups nonempty; 2000 for every present row'},
        'edit_type_counts.csv':'27 rows; official edit_type, turn, n_valid, success, failure; no regression or causal analysis',
        'head_summary.csv.gz':{'rows':31104,'coverage':'3 splits *3 turns *6 objects *576 fixed heads; all-split present 6912 rows and not-yet-present 3456',
            'sessions_total':'572 for all,287 exploration,285 confirmation; each row one turn',
            'mass_n_valid,p_n_valid,E_n_valid':'object-specific finite session count for this fixed identity',
            'mean_mass,mean_mass_percent':'equal sessions after step mean, raw attention share and percent',
            'mean_text_per_token':'equal-session mean of m/actual T body token count; image rows null',
            'mean_p,mean_E':'ratios calculated first inside session; mean of finite ratios, never ratio of aggregate masses',
            'mass_top4_credit_sum,E_top4_credit_sum':'sum of fractional top4 membership, exact ties share remaining slots',
            'mass_top4_frequency,E_top4_frequency':'credit_sum / corresponding valid denominator; raw 0..1, zero mass never credited',
            'mass_top4_denominator,E_top4_denominator':'finite mass n and valid E n; zero scores still in valid denominator',
            'E_gt1_count,E_gt1_fraction,E_gt1_denominator':'strict E>1 among valid E sessions; count/n',
            'zero_mass_count,low_mass_count,invalid_E_count':'present sessions only; zero=exact0,low<=1e-6; invalid E from denominator rule',
            'low_mean_mass':'equal-session mean m<=1e-6; absent null'},
        'head_image_components.csv.gz':'6912 rows; 6 image-turn instances *2 modalities *576, absolute mass only; no replacement of whole-image E',
        'candidates.csv':'96 records; 12 present object-turn instances *2 selection bases *4 ranks; includes exploration and fixed-identity confirmation/all mass/E/rank-frequency/coverage; duplicate identities across bases retained'},
      selection={'file':'metadata/frozen_selection.json','basis':'exploration equal-session mean mass or mean E over all 576 heads, 4 each',
            'ties':'score desc, layer asc,head asc','no_leakage':'frozen SHA/event before confirmation head load; existing all-data descriptions acknowledged',
            'low_mass':'selected mean mass<=1e-6 flagged; no post-confirmation replacement'},
      source_boundary={'texts':'actual role=current/history body token spans, no labels/separators',
            'images':'ViT lo+1..hi-1; VAE lo+2..hi; 576+1024 spatial tokens, 4 image markers outside',
            'units':'absolute share is a common allocation unit, not calibrated functional equivalence of text and image tokens'},
      hash_policy='artifact_manifest binds final source/tables/arrays/figures/fragments/evidence; concise_receipt binds manifest and bundle separately to avoid self-reference'))

def main(scratch):
    selfcheck=read(ROOT/'validation/independent_selfcheck.json');assert selfcheck['status']=='passed'
    for p,h in selfcheck['validated_sha256'].items():assert sha(ROOT/p)==h,('selfcheck binding',p)
    visual=read(ROOT/'validation/visual_review.json');assert visual['status']=='passed'
    figures=read(REPORT/'figure_manifest.json')
    assert len(figures['figures'])==8
    for fig in figures['figures']:assert sha(REPORT/fig['path'])==fig['sha256']
    all_text=(REPORT/'report_fragment.md').read_text()
    links=re.findall(r'\]\((/[^)]+)\)',all_text)
    assert all(Path(p).is_file() for p in links),[p for p in links if not Path(p).is_file()]
    freeze=read(ROOT/'evidence/freeze_event.json');load=read(ROOT/'evidence/confirmation_load_started.json')
    assert freeze['frozen_at']<=load['at'] and freeze['sha256']==load['frozen_sha256']==sha(ROOT/'metadata/frozen_selection.json')
    design=read(ROOT/'metadata/design.json');cluster_splits={}
    split_clusters={'exploration':set(),'confirmation':set()}
    for sid,spec in design['split'].items():
        cluster=spec['cluster'];split=spec['split']
        if cluster in cluster_splits:assert cluster_splits[cluster]==split
        cluster_splits[cluster]=split;split_clusters[split].add(cluster)
    assert len(cluster_splits)==570 and all(len(v)==285 for v in split_clusters.values())
    assert not split_clusters['exploration']&split_clusters['confirmation']
    dictionary()
    # Small original provenance records needed for portable peer interpretation.
    copies=[(EXT/'metadata/design.json','inherited_design.json'),
            (EXT/'metadata/source_manifest.jsonl.gz','v2_source_manifest.jsonl.gz'),
            (EXT/'completion.json','extended_completion.json'),(SCORE/'manifest.json','official_score_manifest.json'),
            (SCORE/'summary.json','official_score_summary.json'),(SCORE/'validation.json','official_score_validation.json'),
            (MIGRATION,'storage_migration.json')]
    for p,name in copies:
        dest=ROOT/'provenance'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest);assert sha(dest)==sha(p)
    write(ROOT/'metadata/audit_instructions.json',dict(task_id=TASK,status='awaiting_peer_audit',
         contents='full ALL-session inputs and derived arrays; not only peer shard',
         peer_real_source_coverage='executor_1 to independently recalculate all its 293 sessions / 879 turns from its producer-local v2 originals',
         full_aggregation='independently recompute ALL 572/1716 outcome/head means, masks, per-token, ranks, selection exploration identities, confirmation review and 2000 bootstrap CIs',
         validation_thresholds=read(ROOT/'validation/independent_selfcheck.json')['formula_thresholds'],
         source_hash_requirement='match source_sha256 to each producer-local actual file; confirm current local mapping without old hostname gate',
         saved_vs_raw_head='saved m is accepted FP32 step mean; compare to raw FP64 step mean with absolute tolerance, then independently recalculate ratios; ranks use saved step-mean m exactly to avoid rounding ties',
         binding='verify artifact_manifest file sizes/SHA; concise_receipt outside bundle binds bundle SHA. Bundle excludes external receipt and itself.',
         transport='commander handles stream transfer; this task opens no service and outputs no credentials'))
    # Rehash every consumed original metadata, migrated image, score and derived input.
    with gzip.open(ROOT/'metadata/final_inputs.jsonl.gz','rt') as f:inputs=[json.loads(x) for x in f]
    for x in inputs:assert Path(x['path']).stat().st_size==x['bytes'] and sha(x['path'])==x['sha256'],x['path']
    initial=read(ROOT/'evidence/resources_initial.json')
    for x in initial['protected']:assert sha(x['path'])==x['sha256']
    # Remove only this task's mktemp directory; no processes or resources are changed.
    assert scratch.is_dir() and str(scratch).startswith('/tmp/'+TASK+'.')
    shutil.rmtree(scratch);assert not scratch.exists()
    write(ROOT/'evidence/temporary_cleanup.json',dict(at=now(),scratch=str(scratch),removed=True,
          temporary_services_started=0,credentials_created=0,other_tasks_resources_changed=False))
    snapshot('final',scratch)
    final=read(ROOT/'evidence/resources_final.json')
    gpu_changes={'initial':initial['gpu']['stdout'],'final':final['gpu']['stdout'],
          'initial_compute_processes':initial['gpu_processes']['stdout'],'final_compute_processes':final['gpu_processes']['stdout'],
          'interpretation':'observed external task evolution; executor_0 CPU analysis issued no GPU/process management command'}
    write(ROOT/'validation/final_self_acceptance.json',dict(status='passed',at=now(),
          paired_turns=1716,unique_keys=1716,actual_RGB_images_checked=2288,valid_IF=1716,source_version='target-token-region-stats-v2',
          rehashed_final_input_files=len(inputs),original_real_selfcheck_turns=9,peer_audit='pending',
          full_head_rows=31104,fixed_heads_per_turn=576,candidate_rows=96,bootstrap_reps=2000,
          freeze_sha256=sha(ROOT/'metadata/frozen_selection.json'),freeze_before_confirmation=True,
          RGB_cluster_split_overlap=0,exploration_clusters=285,confirmation_clusters=285,
          markdown_links_verified=len(links),figure_files=8,visual_review_sha256=sha(ROOT/'validation/visual_review.json'),
          initial_protected_artifacts_unchanged=True,scratch_cleaned=True,GPU_management_commands_issued=0,GPU=gpu_changes))
    facts=read(ROOT/'summary_facts.json');facts.update(final_input_files=len(inputs),selfcheck='passed',scratch_cleaned=True,
          figure_pairs=4,head_summary_rows=31104,peer_audit='pending')
    write(ROOT/'summary_facts.json',facts);write(REPORT/'summary_facts.json',facts)
    write(ROOT/'metadata/bundle_policy.json',dict(task_id=TASK,
          audit_scope='all 572 sessions 1716 turns, including all 293 peer sessions 879 peer turns',
          source_archive='persistent server audit_bundle.tar.gz; commander-only transfer',
          excluded=['audit_bundle.tar.gz','concise_receipt.json','artifact_manifest.json'],
          artifact_manifest='included in bundle, bound by external concise_receipt',
          status='awaiting_peer_audit'))
    files=[]
    for root,base in [(SOURCE,'source'),(ROOT,'analysis'),(REPORT,'reports')]:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.name in ['artifact_manifest.json','concise_receipt.json','audit_bundle.tar.gz']:continue
            if '__pycache__' in p.parts:continue
            files.append(dict(bundle_path=base+'/'+str(p.relative_to(root)),absolute_path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(task_id=TASK,at=now(),status='awaiting_peer_audit',files=files,
          final_inputs_sha256=sha(ROOT/'metadata/final_inputs.jsonl.gz'),source_manifest_sha256=sha(EXT/'metadata/source_manifest.jsonl.gz'),
          frozen_selection_sha256=sha(ROOT/'metadata/frozen_selection.json'),
          exclusions='self manifest excluded from its own files; bundle and external receipt excluded to avoid self-reference')
    write(ROOT/'artifact_manifest.json',manifest)
    archive=ROOT/'audit_bundle.tar.gz'
    with archive.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0) as stream:
            with tarfile.open(fileobj=stream,mode='w|') as tar:
                for x in files:tar.add(x['absolute_path'],arcname=x['bundle_path'],recursive=False)
                tar.add(ROOT/'artifact_manifest.json',arcname='analysis/artifact_manifest.json',recursive=False)
    # Streaming archive verification, with no extracted copy or temp service.
    expected={x['bundle_path']:x for x in files}
    expected['analysis/artifact_manifest.json']={'bytes':(ROOT/'artifact_manifest.json').stat().st_size,'sha256':sha(ROOT/'artifact_manifest.json')}
    seen=set()
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            assert member.isfile() and member.name in expected and member.name not in seen
            file=tar.extractfile(member);actual=hashlib.file_digest(file,'sha256').hexdigest()
            assert member.size==expected[member.name]['bytes'] and actual==expected[member.name]['sha256']
            seen.add(member.name)
    assert seen==set(expected)
    receipt=dict(task_id=TASK,status='awaiting_peer_audit',executor='a800_0',hostname=platform.node(),at=now(),
          coverage={'sessions':572,'turns':1716,'RGB_clusters':570,'valid_IF':1716,'IF_excluded':0,'real_original_selfcheck_turns':9,
                    'full_heads_per_turn':576,'head_summary_rows':31104,'candidate_records':96,'bootstrap_reps':2000,
                    'audit_bundle_sessions':572,'audit_bundle_turns':1716,'peer_shard_sessions':293,'peer_shard_turns':879},
          source_dir=str(SOURCE),analysis_root=str(ROOT),report_root=str(REPORT),audit_bundle=str(archive),
          artifact_manifest_sha256=sha(ROOT/'artifact_manifest.json'),audit_bundle_sha256=sha(archive),audit_bundle_bytes=archive.stat().st_size,
          audit_bundle_members_verified=len(seen),final_inputs_sha256=sha(ROOT/'metadata/final_inputs.jsonl.gz'),
          source_manifest_sha256=sha(EXT/'metadata/source_manifest.jsonl.gz'),selection_sha256=sha(ROOT/'metadata/frozen_selection.json'),
          self_acceptance_sha256=sha(ROOT/'validation/final_self_acceptance.json'),
          report_fragment_sha256=sha(REPORT/'report_fragment.md'),summary_facts_sha256=sha(ROOT/'summary_facts.json'),
          source_files=[x for x in files if x['bundle_path'].startswith('source/')],
          unresolved=['executor_1 independent original/full aggregate/bootstrap audit pending'],
          temporary_cleanup='system mktemp directory removed; no task service or credentials',
          GPU={'state_record':str(ROOT/'evidence/resources_final.json'),'final':final['gpu']['stdout'],
               'final_compute_processes':final['gpu_processes']['stdout'],'management_actions':0},
          restrictions={'commit':False,'push':False,'inference':False,'scoring':False,'intervention':False,'root_document_edit':False})
    write(ROOT/'concise_receipt.json',receipt);write(REPORT/'concise_receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['status','artifact_manifest_sha256','audit_bundle_sha256','audit_bundle_bytes','audit_bundle_members_verified']},ensure_ascii=False))

if __name__=='__main__':
    import platform
    p=argparse.ArgumentParser();p.add_argument('--scratch',type=Path,required=True);main(p.parse_args().scratch)
