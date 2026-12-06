#!/usr/bin/env python3
"""Loopback-only review of own-history pilot inputs and actual focus mappings."""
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
    p.add_argument('--alpha5',type=Path,required=True)
    p.add_argument('--alpha10',type=Path,required=True)
    p.add_argument('--port',type=int,default=38373)
    args=p.parse_args()
    groups={'alpha5':args.alpha5,'alpha10':args.alpha10}
    plan=json.loads((args.alpha5/'plan.json').read_text())
    dataset=json.loads((Path(plan['dataset'])/'dataset.json').read_text())
    samples={s['session_id']:s for s in dataset['samples']}
    cases=[(sid,t) for sid in plan['sessions'] for t in range(1,len(samples[sid]['instructions'])+1)]
    esc=html.escape

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                url=urlparse(self.path);query=parse_qs(url.query)
                group=query.get('group',['alpha5'])[0];root=groups[group]/'results'
                index=int(query.get('case',['0'])[0])
                if not 0<=index<len(cases):raise ValueError('Unavailable case')
                sid,t=cases[index];item=samples[sid];directory=root/sid
                focus_path=directory/'focus'/str(t)/'focus.json'
                focus=json.loads(focus_path.read_text())['focus'] if focus_path.exists() else dict(images=[],texts=[])
                if url.path=='/image':
                    i=int(query['image'][0])
                    if not 0<=i<t:raise ValueError('Unavailable input image')
                    path=directory/('turn_0_input.png' if i==0 else f'turn_{i}.png')
                    with Image.open(path) as im:image=im.convert('RGB')
                    if query.get('boxes',['1'])[0]=='1':
                        draw=ImageDraw.Draw(image)
                        for region in focus['images']:
                            if region['image_id']==f'I{i}':
                                for x0,y0,x1,y1 in region['boxes']:
                                    draw.rectangle([x0*image.width/1000,y0*image.height/1000,x1*image.width/1000,y1*image.height/1000],
                                        outline='red',width=max(2,image.width//250))
                    buffer=io.BytesIO();image.save(buffer,format='PNG');body=buffer.getvalue();kind='image/png'
                elif url.path=='/':
                    link=lambda n:f'/?group={group}&case={n}'
                    navigation=' '.join(f'<a href="{link(n)}">{n+1}</a>' for n in range(len(cases)))
                    navigation+=' | '+' '.join(f'<a href="/?group={name}&case={index}">{name}</a>' for name in groups)
                    indices=sorted({t-1}|{int(r['image_id'][1:]) for r in focus['images']},reverse=True)
                    panels=''.join(f'<figure><figcaption>I{i} / Image #{i+1} '+('LATEST' if i==t-1 else 'HISTORY')+
                        f'</figcaption><img src="/image?group={group}&case={index}&image={i}"></figure>' for i in indices)
                    selections={int(r['instruction_id'][1:]):r['spans'] for r in focus['texts']}
                    texts=[]
                    for turn,text in enumerate(item['instructions'][:t],1):
                        intervals=[(r['start'],r['end']) for r in selections.get(turn,[])]
                        content=''.join('<mark>'+esc(c)+'</mark>' if any(a<=i<b for a,b in intervals) else esc(c) for i,c in enumerate(text))
                        texts.append(f'<p><b>T{turn}'+(' CURRENT' if turn==t else '')+'</b> '+content+'</p>')
                    meta_path=directory/f'turn_{t}.json'
                    if meta_path.exists():
                        backend=json.loads(meta_path.read_text())['backend'];e=backend['intervention']
                        evidence=dict(status=e['status'],key_counts=e['object_token_counts'],summary=e['summary'],
                            mapping=[dict(id=r['id'],count=len(r['keys']),first_keys=r['keys'][:8],
                                boxes=r.get('boxes'),geometry=r.get('geometry'),spans=r.get('spans')) for r in e['focus_mapping']],
                            stages=backend['seconds'])
                    else:evidence=dict(status='selector or generation pending; no completed mapping evidence yet')
                    body=('<!doctype html><meta charset="utf-8"><title>Joint focus review</title><style>'
                        'body{font:17px system-ui;margin:20px;max-width:1500px}nav a{display:inline-block;padding:5px}'
                        '.panels{display:flex;align-items:flex-start;gap:18px}figure{margin:0;flex:1}img{max-width:100%;max-height:60vh;object-fit:contain}'
                        'mark{background:#ffe281}pre{white-space:pre-wrap;font-size:14px}p{white-space:pre-wrap}</style>'
                        f'<nav>{navigation}</nav><h2>{esc(group)} {index+1}/{len(cases)} {esc(sid)} T{t}</h2>'
                        '<p>Actual own-history inputs; no GT or baseline-generated history.</p>'
                        f'<p><b>Current instruction:</b> {esc(item["instructions"][t-1])}</p><div class="panels">{panels}</div>'
                        '<details open><summary>Instructions and selected phrases</summary>'+''.join(texts)+'</details>'
                        '<details open><summary>Actual mapping and attention evidence</summary><pre>'+esc(json.dumps(evidence,ensure_ascii=False,indent=2))+'</pre></details>'
                        '<details><summary>VLM selection</summary><pre>'+esc(json.dumps(focus,ensure_ascii=False,indent=2))+'</pre></details>').encode()
                    kind='text/html; charset=utf-8'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
                self.end_headers();self.wfile.write(body)
            except (ValueError,KeyError,FileNotFoundError) as error:self.send_error(400,str(error))
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
