import argparse
from pathlib import Path
from .common import DEFAULT_OUTPUT,PROJECT


def main():
    p=argparse.ArgumentParser(description='Third-turn paired EdiVal intervention effects')
    p.add_argument('action',choices=['prepare','pixels','benchmark','score','aggregate','validate','job'])
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    from .common import RUN
    default_batch='edival_local_t3_a2_v1_b12' if RUN.startswith('edival_local_') else 'edival_global_t3_a2_v1'
    p.add_argument('--intervention',type=Path,default=PROJECT/'outputs/interventions'/default_batch)
    p.add_argument('--baseline-score',type=Path,default=PROJECT/'outputs/sixrun_20261007/experiment/scoring/edival_chat')
    p.add_argument('--shard',type=int,choices=range(4))
    p.add_argument('--gpu',type=int,choices=[0,1])
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--stage',choices=['if','cc'])
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--card-check',action='store_true')
    p.add_argument('--flows-only',action='store_true',help='Engineering full-IF curve only; never publishes a production configuration')
    p.add_argument('--requests-only',action='store_true',help='Engineering request curve only; never publishes a production configuration')
    p.add_argument('--attempt',default='',help='Named create-only engineering attempt; does not replace prior evidence')
    p.add_argument('--kind',choices=['benchmark','score'])
    a=p.parse_args()
    if a.action in ('benchmark','score','job') and (a.shard is None or a.gpu is None):p.error('GPU actions require --shard and --gpu')
    if a.action=='score' and a.stage is None:p.error('score requires --stage')
    if a.action=='job' and a.kind is None:p.error('job requires --kind')
    if a.action in ('prepare','pixels'):
        from . import prepare
        getattr(prepare,a.action)(a)
    elif a.action=='benchmark':
        from .benchmark import benchmark
        benchmark(a)
    elif a.action=='score':
        from .scoring import score
        score(a)
    elif a.action=='aggregate':
        from .statistics import aggregate
        aggregate(a)
    elif a.action=='validate':
        from .validate import validate
        validate(a)
    else:
        from .manage import job
        job(a)
