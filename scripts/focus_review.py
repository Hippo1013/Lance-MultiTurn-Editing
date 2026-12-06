#!/usr/bin/env python3
"""Read-only, loopback-only viewer of selector inputs, boxes and quotations."""
import argparse
import html
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
from pathlib import Path
from urllib.parse import urlparse,parse_qs

from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Standalone development output')
    p.add_argument('--dataset',type=Path,default=Path('/media/datasets/lihaoran/chs/dataset/优质评测样本'))
    p.add_argument('--port',type=int,default=38373)
    args=p.parse_args()
    data=json.loads((args.dataset/'dataset.json').read_text())
    samples={s['session_id']:s for s in data['samples']}
    manifest=json.loads((args.root/'development.json').read_text())
    if manifest.get('protocol')!='original-first-turn-v1' or manifest.get('generated_history') is not False:
        raise ValueError('Prompt review requires original images and first-turn instructions only')
    cases=manifest['cases']
    if any(t!=1 for _,t in cases):raise ValueError('Only first-turn development inputs may be reviewed')
    esc=html.escape

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                url=urlparse(self.path);query=parse_qs(url.query)
                index=int(query.get('case',['0'])[0])
                if not 0<=index<len(cases):raise ValueError('Unavailable case')
                sid,t=cases[index];item=samples[sid]
                selected_path=args.root/sid/str(t)/'focus.json'
                selected=json.loads(selected_path.read_text())['focus'] if selected_path.exists() else dict(images=[],texts=[])
                if url.path=='/image':
                    image_index=int(query['image'][0])
                    if not 0<=image_index<t:raise ValueError('Unavailable image')
                    path=args.dataset/item['source_image']
                    with Image.open(path) as source:image=source.convert('RGB')
                    if query.get('boxes',['1'])[0]=='1':
                        draw=ImageDraw.Draw(image)
                        for region in selected['images']:
                            if region['image_id']==f'I{image_index}':
                                for box in region['boxes']:
                                    draw.rectangle([box[0]*image.width/1000,box[1]*image.height/1000,
                                                    box[2]*image.width/1000,box[3]*image.height/1000],outline='red',width=max(2,image.width//250))
                    buf=io.BytesIO();image.save(buf,format='PNG');body=buf.getvalue();kind='image/png'
                elif url.path=='/':
                    spans={int(x['instruction_id'][1:]):x['spans'] for x in selected['texts']}
                    instructions=[]
                    for turn,text in enumerate(item['instructions'][:t],1):
                        intervals=sorted({(s['start'],s['end']) for s in spans.get(turn,[])})
                        chars=[]
                        for c,char in enumerate(text):
                            chars.append(('<mark>'+esc(char)+'</mark>') if any(a<=c<b for a,b in intervals) else esc(char))
                        instructions.append(f'<p><b>T{turn}{" [CURRENT]" if turn==t else ""}</b> '+''.join(chars)+'</p>')
                    images=sorted({t-1}|{int(x['image_id'][1:]) for x in selected['images']},reverse=True)
                    panels=''.join(f'<figure><figcaption>I{i}'+(' [LATEST]' if i==t-1 else ' [HISTORY]')+
                        '</figcaption>'+f'<img src="/image?case={index}&image={i}"></figure>' for i in images)
                    links=' '.join(f'<a href="/?case={i}">{i+1}</a>' for i in range(len(cases)))
                    body=(f'<!doctype html><meta charset="utf-8"><title>Focus review</title><style>'
                        'body{font:17px system-ui;margin:20px;max-width:1500px}nav a{padding:7px}mark{background:#ffe281}'
                        '.panels{display:flex;align-items:flex-start;gap:15px}figure{margin:0;flex:1}img{max-width:100%;max-height:65vh;object-fit:contain}'
                        'pre{white-space:pre-wrap;font-size:14px}p{white-space:pre-wrap}</style>'
                        f'<nav>{links}</nav><h2>{index+1}/{len(cases)} {esc(sid)} / T{t}</h2>'
                        f'<p><b>当前要求：</b>{esc(item["instructions"][t-1])}</p><div class="panels">{panels}</div>'
                        '<details open><summary>原文与所选片段</summary>'+''.join(instructions)+'</details>'
                        '<details><summary>完整选择 JSON</summary><pre>'+esc(json.dumps(selected,ensure_ascii=False,indent=2))+'</pre></details>'
                        '<details><summary>全部输入图像</summary>'+''.join(f'<p>I{i}</p><img loading="lazy" src="/image?case={index}&image={i}&boxes=0">' for i in range(t))+'</details>').encode()
                    kind='text/html; charset=utf-8'
                else:
                    self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
                self.end_headers();self.wfile.write(body)
            except (ValueError,KeyError,FileNotFoundError) as error:
                self.send_error(400,str(error))
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
