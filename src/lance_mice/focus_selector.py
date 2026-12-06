"""One-shot VLM selection with durable first responses and identity-bound reuse."""
from __future__ import annotations

import base64
import io
import json
import os
import errno
import hashlib
import itertools
import time
import urllib.request
import urllib.error
from pathlib import Path

from .focus import resolve_focus, require
from .images import image_hash
from .protocol import digest, derive_seed
from .runner import write_json
from .focus_json import decode_focus_json


class FocusSelectionError(ValueError):
    """A saved selection problem isolated to this session, not the whole batch."""

PROMPT = '''假设你要遵循当前用户指令，编辑最新一张图像。下面按时间顺序提供全部历史图片和原始指令。请从完成本次编辑的角度，选择最需要关注的图像区域和指令片段。
未选内容仍会完整输入编辑模型；这里只选择需要额外关注的重点。先理解完整编辑语义，再确定图像区域，每个框都应有明确用途。
图像框需要同时覆盖实际编辑空间和解释指令所必需的视觉依据：编辑动作、对象或部位、目标属性、数量、位置关系及保留条件。不要一律紧贴对象，也不要无差别扩大为全图。框是额外关注区域，可以包含关系参照物；它不是仅允许修改框内像素的掩码。
图像选择与历史引用：
- 最新输入是I(n-1)，当前指令是Tn。选择图像时包含最新图片；只有恢复、复制、比较、身份追踪或风格合成确实需要历史视觉证据时，才增加对应历史图片。图片、框的数量按语义需要决定，不为凑数增加，也不为了少框遗漏必要区域。
- 指令中的Image #k对应Ik-1，例如Image #1为I0。明确引用不同图片的对象、背景或风格时，分别找到真实来源和最新图中的目标区域。最新图外观近似不代表可以省略明确指定的历史来源。不要把历史图坐标直接套在最新图上。
- it、its、them、their等指代须结合完整历史确定对象；替换后的新对象可承接后续指代。历史编辑只作为线索，最终以每张实际图片中可见的对象和位置为准。
- 若预设数量、位置或对象描述与当前图片不符，选择仍能可靠识别的实际对象并在reason说明差异。例如只剩一只斑马时，不为“右边的斑马”虚构第二只。目标缺失时，历史图只能作为明确标注的参考，不能声称最新图仍有该对象；不得擅自把当前任务改成恢复对象。没有任何可可靠选择的图像区域时，允许images:[]，不编造坐标。

按编辑类型确定区域：
- 新增、复制、数量增加：覆盖可容纳新增对象的真实放置区域，以及确定位置、大小和关系所必需的参照物。添加物尚不存在，不能只框一个现有对象。例如在黄狗左边加狗，框须覆盖原黄狗和其左侧可放置区域；在右上角狗的右边加狗，同时解释“右上角”定位和“右边”放置。两者相邻可合成一个框，分离则分别框选。改变数量须关注现有实例集合和新增或移除空间。
- 删除、替换、相对位置与序数定位：覆盖被编辑对象；“左边那只”“第二个”“某物上方”等依赖比较时，同时覆盖必要的同类对象或关系参照物。例如两只斑马中删除左边那只，须让所选区域包含两只斑马以表达左右关系。替换还需保留原对象位置及新对象合理占据的空间。若仅剩唯一目标，则按实际唯一对象定位，不补造比较对象。区分画面左右、对象自身左右和明确指定的视角。
- 颜色、材质、纹理、局部装饰：覆盖实际要变化的表面或部位；只有属性作用于整件对象时才框整件。粉色饰边改深粉色应定位饰边，椅子框架换材质应关注框架和与坐垫的分界。必要时包含对象身份或部位定位的上下文，不因对象很大就将无关区域全部纳入。
- 移动、旋转、姿态、交互：覆盖原有部位或对象、变化所需的目标空间及关系锚点；手遮嘴须覆盖手、嘴和运动所需空间，朝向窗户须包含椅子和窗户。不要仅框当前位置而漏掉目标空间。
- 背景替换、主体保留：覆盖实际背景及主体边界，并依据完整保留要求识别所有关键保留对象；不能用只框前景代替背景定位，也不能遗漏指令列出的保留对象。矩形无法精确避开前景时，可分框覆盖主要背景区域；必要的大框可包含前景上下文，reason须说明其用途和矩形近似，不能把它描述成精确分割或保护掩码。
- 全局风格、整体色调、天气、全局光照、镜头与构图变化：范围确为整幅图时使用全图；只改变局部天空、灯光或局部风格时选择实际作用区域。跨图合成须区分内容来源、风格或背景来源、最新图的应用范围。
- 文字、数字、标志、图案编辑：定位实际文字行、数字、标志或图案及必要的承载表面，保留辨认和重绘所需边缘空间；不要只因文字在衣服上就框整个人。理解原指令中的准确内容、大小写、数量和替换关系，不把目标内容误当成当前图中已存在的内容。
- 多动作、多对象及否定或保留条件：逐项检查完整语义，覆盖各动作的实际区域与必要参照。可分别框选互不相邻区域；同一片区域承担多个作用时合并，避免重复框。保留对象只有在解释边界、身份或关系确有需要时才额外框选；被框选不表示应被修改。

输出前核对：编辑目标或放置空间是否覆盖；指令中的关系、数量和保留条件能否由所选区域解释；是否混淆历史与最新状态；每个框是否有具体作用。局部任务不要无理由全图，复杂任务不要为了框数少而漏掉语义。
框使用对应原始、未裁剪图像的[x_min,y_min,x_max,y_max]，归一化到0..1000，满足0<=x_min<x_max<=1000及0<=y_min<y_max<=1000。每个images条目使用唯一真实image_id和非空boxes；reason简短说明框所覆盖的编辑空间、参照关系或历史来源，存在可见状态不符时如实指出。无需输出推理过程。

选择当前指令，必要时额外一条历史指令；每条最多三个核心短语，每段通常1–6个英文词，不要复制整句或把多个要求合成一段。例如“Change the red ball to blue”可选“red ball”和“blue”。优先对象，再按需选择动作、位置、目标属性或保留要求；关键否定不能丢。quote必须逐字复制原文，不翻译、不改写、不凑数。occurrence是片段在该条原文中第几次出现，从1开始。
若当前指令中的it、its、them、their等代词可明确指向历史对象，除当前指令片段外，必须在texts中额外选择一条命名该对象的历史指令，并在spans中逐字选出对应的名词或名词短语。上一条指令若也只有代词，继续向前查找，不能仅在reason中说明指代。
输出格式：{"images":[{"image_id":"I0","boxes":[[100,100,500,500]],"reason":"简短理由"}],"texts":[{"instruction_id":"T1","spans":[{"quote":"原文片段","occurrence":1}]}]}。使用输入中的真实ID和原文。
最终回答只能是以{开头、以}结尾的JSON对象。禁止Markdown代码块，禁止任何前后说明。'''
MODEL = 'Qwen/Qwen3.8-Flash-Next-FP8'
SERVING = dict(tp=4, pp=1, dp=1, expert_parallel=True, all2all_backend='naive',
               max_model_len=32768, max_images=10, max_pixels=1048576,
               weights='official-fp8', moe_backend='marlin', kv_dtype='bfloat16', indexer_kv_dtype='bf16',
               ngram_cpu_offload=True, eager=True, prefix_cache=False, speculative_decoding=False)
SERVING['kv_cache_memory_bytes']=4294967296
SERVING['ngram_lookup']='sm80-ple-fp8-byte-gather-v1'


def messages(images, instructions, numbered=False, prompt=PROMPT):
    require(len(images) == len(instructions) and 1 <= len(images) <= 10, 'Full image/instruction history required')
    content = []
    for i, (image, text) in enumerate(zip(images, instructions)):
        label = f'I{i}' + (f' (原始编号 Image #{i+1})' if numbered else '')
        content.append(dict(type='text', text=label))
        stream = io.BytesIO()
        image.convert('RGB').save(stream, format='PNG')
        content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode())))
        content.append(dict(type='text', text=f'T{i+1}' + (' [当前指令]' if i+1 == len(instructions) else ' [历史指令]') + ':\n'+text))
    return [dict(role='system', content=prompt), dict(role='user', content=content)]


class FocusSelector:
    def __init__(self, base_url, model_identity, *, prompt=PROMPT, timeout=900):
        require(base_url.startswith(('http://127.0.0.1:', 'http://localhost:')), 'Use a local VLM endpoint or SSH tunnel')
        self.url, self.timeout, self.prompt = base_url.rstrip('/')+'/chat/completions', timeout, prompt
        self.config = dict(model=MODEL, model_identity=model_identity, prompt=prompt, prompt_sha256=digest(prompt),
                           serving=SERVING,
                           sampling=dict(temperature=1., top_p=.95, top_k=20, max_tokens=4096,
                                         enable_thinking=True, preserve_thinking=False), version='focus-selector-v1')
        self.identity = digest(self.config)

    def select(self, session_id, images, instructions, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        request_identity = dict(selector=self.identity, session_id=session_id, instructions=list(instructions),
                                image_hashes=[image_hash(im) for im in images],
                                seed=derive_seed(42, session_id, 'focus', len(instructions)))
        fingerprint = digest(request_identity)
        raw_path, plan_path = directory/'response.json', directory/'focus.json'
        if raw_path.exists():
            raw = json.loads(raw_path.read_text())
            require(raw['fingerprint'] == fingerprint and raw['request'] == request_identity, 'Focus request changed on resume')
        else:
            if plan_path.exists() or (directory/'request.json').exists():
                raise FocusSelectionError('Ambiguous interrupted VLM request; retained for review, no automatic resend')
            write_json(directory/'request.json', dict(fingerprint=fingerprint, request=request_identity, selector=self.config))
            payload = dict(model=MODEL, messages=messages(images, instructions, session_id.startswith('weave/'), self.prompt),
                           temperature=1., top_p=.95, top_k=20, max_tokens=4096, seed=request_identity['seed'],
                           chat_template_kwargs=dict(enable_thinking=True, preserve_thinking=False))
            request = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                             headers={'Content-Type': 'application/json'}, method='POST')
            started = time.perf_counter()
            try:
                # Only connection failures known to precede dispatch are retried.
                compatible = os.environ.get('LANCE_FOCUS_SELECTION_POLICY') == 'compatible'
                for attempt in itertools.count() if compatible else range(30):
                    try:
                        with urllib.request.urlopen(request, timeout=self.timeout) as response:
                            result = json.load(response)
                        break
                    except urllib.error.URLError as exc:
                        reason=getattr(exc,'reason',None)
                        if getattr(reason,'errno',None) not in (errno.ECONNREFUSED,errno.ENETUNREACH,errno.EHOSTUNREACH) or (not compatible and attempt==29):
                            raise
                        write_json(directory/'connection-retry.json',dict(attempts=attempt+1,pre_dispatch=True,error=str(exc)))
                        time.sleep(5)
            except Exception as exc:
                error=dict(type=type(exc).__name__,message=str(exc),fingerprint=fingerprint)
                if hasattr(exc,'read'):
                    error['response_body']=exc.read(65536).decode('utf-8',errors='replace')
                write_json(directory/'error.json',error)
                raise FocusSelectionError(f'VLM request failed; original request retained: {exc}') from exc
            raw = dict(fingerprint=fingerprint, request=request_identity, response=result,
                       seconds=time.perf_counter()-started)
            write_json(raw_path, raw)
        choices = raw['response'].get('choices', [])
        if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict) or choices[0].get('finish_reason')!='stop':
            raise FocusSelectionError('Incomplete or ambiguous VLM response retained; no resampling')
        message=choices[0].get('message')
        content = message.get('content') if isinstance(message,dict) else None
        if not isinstance(content,str):raise FocusSelectionError('Missing VLM final JSON')
        try:
            parsed,repair=decode_focus_json(content)
            focus=resolve_focus(parsed,instructions)
            if os.environ.get('LANCE_FOCUS_SELECTION_POLICY') == 'compatible':
                from .focus_compatible import resolve_compatible_focus, POLICY
                _, warnings = resolve_compatible_focus(parsed, instructions)
                if warnings:
                    write_json(directory/'selection-notes.json', dict(policy=POLICY, warnings=warnings))
        except (ValueError,TypeError,KeyError,IndexError) as exc:raise FocusSelectionError(str(exc)) from exc
        if repair is not None:
            repair['raw_response_sha256']=hashlib.sha256(raw_path.read_bytes()).hexdigest()
            repair_path=directory/'response-format-repair.json'
            if repair_path.exists():require(json.loads(repair_path.read_text())==repair,'Saved format completion changed')
            else:write_json(repair_path,repair)
        resolved = dict(fingerprint=fingerprint, focus=focus, focus_sha256=digest(focus),
                        selector_identity=self.identity, seconds=raw['seconds'], usage=raw['response'].get('usage'))
        if plan_path.exists():
            require(json.loads(plan_path.read_text()) == resolved, 'Saved focus plan changed')
        else:
            write_json(plan_path, resolved)
        return resolved
