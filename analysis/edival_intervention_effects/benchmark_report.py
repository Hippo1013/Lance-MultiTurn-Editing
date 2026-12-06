"""Publish raw request throughput and exact-response differences without accepting a scorer."""
import argparse
from collections import Counter
from datetime import datetime as DateTime
from pathlib import Path
import json
from .common import *
from .compatibility import difference_kind


def publish(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);m=manifest(root);source=root/'benchmark/request_curve/card_0'
    records=[read(p) for p in sorted((source/'packets').glob('*/result.json'))]
    assert {r['concurrency'] for r in records}==set(range(1,33))
    samples=[json.loads(line) for line in (source/'device_memory_samples.jsonl').open()]
    rows=[]
    for r in records:
        if 'requests_per_second' not in r:
            rows.append(dict(concurrency=r['concurrency'],status='failed',error=r.get('error'),requests_per_second=None))
            continue
        assert r['requests']==256
        counts=Counter(difference_kind(p,o) for p,o in zip(m['benchmark']['packets'],r['outputs']))
        stop=DateTime.fromisoformat(r['at']).timestamp();start=stop-r['seconds']
        window=[s for s in samples if start<=s['time']<=stop]
        assert window,'Missing device telemetry coverage'
        rows.append(dict(status=r['status'],concurrency=r['concurrency'],requests=256,seconds=r['seconds'],
            requests_per_second=r['requests_per_second'],exact=counts['exact'],
            binary_format_only=counts['binary_format_only'],other_response_difference=counts['other_response_difference'],
            prompt_token_difference=counts['prompt_tokens'],peak_gpu_memory_bytes=max(s['memory_bytes'] for s in window),
            device_samples=len(window),source=bound(source/f"packets/b{r['concurrency']:02d}/result.json")))
    rows.sort(key=lambda r:r['concurrency']);valid=[r for r in rows if r['requests_per_second'] is not None];best=max(valid,key=lambda r:r['requests_per_second'])
    base=rows[0]['requests_per_second'];dest=root/'request_benchmark_report';dest.mkdir(exist_ok=False)
    summary=dict(status='engineering_only',production_configuration_selected=False,rows=rows,
        raw_fastest=best['concurrency'],raw_fastest_requests_per_second=best['requests_per_second'],speedup=best['requests_per_second']/base,
        manifest_sha256=sha(root/'manifest.json'),runtime=runtime_identity(),at=now(),
        memory_scope='whole GPU; 0.2-second NVML sampled peak; includes detector and vLLM engine',
        limitations=['request-only single timed pass; not complete IF throughput',
                     'original strict token gate not passed; no production configuration',
                     'first-pass curve may include input-shape JIT; steady-state repetitions still required'])
    write(dest/'summary.json',summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'savefig.bbox':'tight'})
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.3))
    xs=[r['concurrency'] for r in rows];rates=[r['requests_per_second'] if r['requests_per_second'] is not None else float('nan') for r in rows]
    axes[0].plot(xs,rates,'o-',markersize=3,color='#457b9d')
    axes[0].scatter([best['concurrency']],[best['requests_per_second']],color='#e76f51',s=45,zorder=3)
    axes[0].annotate(f"B{best['concurrency']}: {best['requests_per_second']:.2f}/s",(best['concurrency'],best['requests_per_second']),xytext=(-80,-25),textcoords='offset points')
    axes[0].set(xlabel='Concurrent requests (1–32)',ylabel='Requests / second',title='Frozen 256-request engineering replay')
    binary=[r.get('binary_format_only',0) for r in rows];other=[r.get('other_response_difference',0) for r in rows]
    axes[1].bar(xs,binary,label='Binary-answer format only',color='#2a9d8f')
    axes[1].bar(xs,other,bottom=binary,label='Other response differences',color='#e76f51')
    axes[1].set(xlabel='Concurrent requests (1–32)',ylabel='Different responses / 256',title='Raw token differences against archived first answers')
    axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xticks(range(1,33,2));ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(dest/'request_throughput.png',dpi=200);fig.savefig(dest/'request_throughput.pdf');plt.close(fig)
    lines=['# 裁判请求批处理工程测试','',
        '冻结历史第三轮请求256条，单模型实际多请求batch覆盖1–32全部整数并发度。每档一次计时，模型加载与显式预热另列；首轮仍可能包含未覆盖输入形状的JIT，因此不是稳态完整IF性能结论。',
        '',f"请求层本次最高吞吐为B{best['concurrency']}的{best['requests_per_second']:.3f}请求/秒，B1为{base:.3f}请求/秒，相对{best['requests_per_second']/base:.3f}倍。",
        '', '![请求吞吐与回答差异](request_throughput.png)','',
        '## 并发度比较','',
        '| 并发 | 请求/秒 | 相对B1 | token完全一致 | 二元回答格式差异 | 其他回答差异 | 采样显存峰值/GiB |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['requests_per_second'] is None:
            lines.append(f"| {r['concurrency']} | failed | NA | NA | NA | NA | NA |")
            continue
        lines.append(f"| {r['concurrency']} | {r['requests_per_second']:.3f} | {r['requests_per_second']/base:.3f} | {r['exact']} | {r['binary_format_only']} | {r['other_response_difference']} | {r['peak_gpu_memory_bytes']/2**30:.2f} |")
    lines+=['','## 兼容性与适用范围','',
        'B1有两条YES／NO大小写和句末标点差异。恢复原LLM构造参数后仍为相同两条。原生首答保持原件，未替换。其他回答差异可包含引号或其他文本变化；本表只分类原始回答差异，不据此推断IF得分变化。',
        '当前逐token门槛没有通过，本测试没有发布生产评分配置。完整IF流程、三次稳态复测、其他三卡验证和正式4004项IF／CC尚未完成。请求层最高吞吐不能替代完整评分吞吐。',
        '显存来自全卡NVML每0.2秒采样，包含检测器和vLLM子进程；原始r6结果中的peak_torch_allocated_bytes=0仅是父进程的PyTorch统计，不能作为裁判模型显存。此处使用独立设备采样重新汇总，不改原始回执。',
        '',f"输入manifest SHA256：`{summary['manifest_sha256']}`。完整原始回答、token及各档结果留在服务器benchmark/request_curve/card_0/。"]
    (dest/'裁判请求批处理测试.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);a=p.parse_args();publish(a.output)
