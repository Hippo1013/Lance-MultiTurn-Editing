#!/usr/bin/env python3
"""Build a self-contained local page from the source-bound small pilot export."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

WORDS={
 'lme/lme-0002':[
 ['柔和水彩风格','可见纸张纹理','晕染边缘'],['白色沙发','深炭灰色'],
 ['色块分明','像素艺术风格','调色板有限'],['添加一只','更小的幼猫','蜷缩着','在猫旁边'],
 ['冷蓝灰色','色温'],['两只猫','坐直'],['温暖的棕褐色调','复古单色效果'],
 ['沙发','替换','木制摇椅'],['折叠的针织毯子','两只猫'],['移除','较小的幼猫']],
 'weave/weave-023':[['咖啡杯'],['从侧面射入的日光'],['空杯子'],['替换','咖啡杯'],['笔','自动铅笔']],
 'i2ebench/i2e-BGReplacement-0032_jpg':[['背景','沙漠'],['海滩']],
}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--viewer',type=Path,required=True);a=p.parse_args()
    root=a.viewer;catalog=json.loads((root/'data/catalog.json').read_text());total=0
    for path,expected in catalog['assets'].items():
        assert hashlib.sha256((root/'data'/path).read_bytes()).hexdigest()==expected['sha256']
    for group in catalog['groups']:
        for sample in group['sessions']:
            for row in sample['turns']:
                n=row['turn'];instruction=sample['instructions'][n-1];ranges=[]
                for word in WORDS[sample['id']][n-1]:
                    start=instruction['zh'].find(word);assert start>=0,(sample['id'],n,word)
                    ranges.append([start,start+len(word)])
                row['zh_ranges']=ranges
                row['zh_annotation_source']=hashlib.sha256((instruction['en']+'\n'+instruction['zh']).encode()).hexdigest()
                for selected in row['focus']['texts']:
                    text=sample['instructions'][int(selected['instruction_id'][1:])-1]['en']
                    for span in selected['spans']:assert text[span['start']:span['end']]==span['quote']
                total+=1
    assert total==18
    catalog['zh_highlight_note']='中文粗体为人工对照翻译的阅读标注；VLM实际选择以英文原文及其字符区间为准。'
    (root/'data/catalog.js').write_text('window.PILOT_DATA = '+json.dumps(catalog,ensure_ascii=False)+';\n')
    templates=Path(__file__).resolve().parents[1]/'web'
    for source,destination in [('focus-pilot.html','index.html'),('focus-pilot.css','style.css'),('focus-pilot.js','app.js')]:
        shutil.copyfile(templates/source,root/destination)
    verification=dict(status='passed',turns=total,images=len(catalog['assets']),
        english_spans_exact=True,source_bound_cached_translations=True,
        chinese_highlights='manual semantic reading aid; not model token offsets',
        files={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['index.html','style.css','app.js','data/catalog.json','data/catalog.js']})
    (root/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2))
    print(json.dumps(dict(status='passed',turns=total,images=len(catalog['assets']))))


if __name__=='__main__':main()
