'use strict';
const data=window.PILOT_DATA,$=id=>document.getElementById(id);
let group=0,sample=0,turn=0;
const names={'lme/lme-0002':['LME','水彩与猫'],'weave/weave-023':['WEAVE','历史咖啡杯'],'i2ebench/i2e-BGReplacement-0032_jpg':['I2EBench','背景替换']};
const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function highlight(text,ranges){let out='';for(let i=0;i<text.length;i++){const yes=ranges.some(([a,b])=>a<=i&&i<b),before=i>0&&ranges.some(([a,b])=>a<=i-1&&i-1<b);if(yes&&!before)out+='<strong>';if(!yes&&before)out+='</strong>';out+=esc(text[i]);}if(text.length&&ranges.some(([a,b])=>a<=text.length-1&&text.length-1<b))out+='</strong>';return out;}
function picture(path,label,boxes=[]){return `<figure><figcaption>${esc(label)}<span>${boxes.length?'VLM 框选':'未框选'}</span></figcaption><button class="picture" aria-label="放大${esc(label)}"><img src="data/${esc(path)}" alt="${esc(label)}"><svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">${boxes.map(([x0,y0,x1,y1])=>`<rect x="${x0}" y="${y0}" width="${x1-x0}" height="${y1-y0}"/>`).join('')}</svg></button></figure>`;}
function instruction(s,row,id){const n=Number(id.slice(1)),text=s.instructions[n-1],selected=row.focus.texts.find(r=>r.instruction_id===id);return `<div class="instruction-label">${n===row.turn?'当前指令':'历史指令'} ${id}</div><h3>${highlight(text.zh,n===row.turn?row.zh_ranges:[])}</h3><div class="english" lang="en">${highlight(text.en,(selected?.spans||[]).map(r=>[r.start,r.end]))}</div>`;}
function render(){const g=data.groups[group],s=g.sessions[sample],row=s.turns[turn],n=row.turn;document.body.classList.toggle('hide-boxes',!$('boxes').checked);
 $('groups').innerHTML=data.groups.map((g,i)=>`<button class="${i===group?'active':''}" data-group="${i}">${g.label}${g.partial?' · 首轮':''}</button>`).join('');
 $('sessions').innerHTML=g.sessions.map((s,i)=>{const label=names[s.id];return `<button class="${i===sample?'active':''}" data-sample="${i}">${label[1]}<small>${label[0]} · ${s.turns.length} 轮</small></button>`;}).join('');
 $('sessionLabel').textContent=`${names[s.id][0]} / ${s.id.split('/')[1]}${g.partial?' · 中止前的已完成结果':''}`;$('roundTitle').textContent=`第 ${n} 轮 / ${s.turns.length} 轮`;
 $('turns').innerHTML=s.turns.map((r,i)=>`<button class="${i===turn?'active':''}" data-turn="${i}" aria-label="第${r.turn}轮">${r.turn}</button>`).join('');
 $('instruction').innerHTML=instruction(s,row,'T'+n);
 const latest=n-1,selected=new Map(row.focus.images.map(r=>[Number(r.image_id.slice(1)),r]));const inputs=[latest,...Array.from(selected.keys()).filter(i=>i!==latest).sort((a,b)=>b-a)];
 const label=i=>(i===0?'原图 ':'')+`I${i}`+(s.id.startsWith('weave/')?` / Image #${i+1}`:'');
 $('images').innerHTML=inputs.map(i=>picture(s.images[i],(i===latest?'当前输入 · ':'历史参考 · ')+label(i),selected.get(i)?.boxes||[])).join('')+picture(s.images[n],`本轮结果 I${n}`);
 $('images').classList.toggle('three',inputs.length===2);
 $('images').lastElementChild.querySelector('figcaption span').textContent='首次生成';
 $('historyText').innerHTML=row.focus.texts.filter(x=>x.instruction_id!=='T'+n).map(x=>`<section class="instruction">${instruction(s,row,x.instruction_id)}</section>`).join('');
 const evidence={关注图片:row.focus.images,关注原文:row.focus.texts,实际key数量:row.counts,平均份额变化:`${(100*row.attention.mean_pre_mass).toFixed(2)}% → ${(100*row.attention.mean_post_mass).toFixed(2)}%`,调用秒数:row.wall_seconds.toFixed(2),说明:'平均份额为汇总值，倍率公式在汇总前逐位置验证。'};
 $('evidence').innerHTML='<pre>'+esc(JSON.stringify(evidence,null,2))+'</pre>';$('previous').disabled=turn===0;$('next').disabled=turn===s.turns.length-1;
 const url=new URL(location.href);url.hash=`${g.id}/${sample}/${turn}`;history.replaceState(null,'',url);
}
document.addEventListener('click',event=>{const button=event.target.closest('button');if(!button)return;if(button.dataset.group!==undefined){group=Number(button.dataset.group);sample=turn=0;render();}else if(button.dataset.sample!==undefined){sample=Number(button.dataset.sample);turn=0;render();}else if(button.dataset.turn!==undefined){turn=Number(button.dataset.turn);render();}else if(button.classList.contains('picture')&&!$('zoom').open){$('zoomContent').innerHTML=button.closest('figure').outerHTML;$('zoom').showModal();}});
$('boxes').onchange=render;$('previous').onclick=()=>{if(turn>0){turn--;render();}};$('next').onclick=()=>{if(turn<data.groups[group].sessions[sample].turns.length-1){turn++;render();}};$('closeZoom').onclick=()=>$('zoom').close();
document.addEventListener('keydown',event=>{if($('zoom').open)return;if(event.key==='ArrowLeft')$('previous').click();if(event.key==='ArrowRight')$('next').click();});
const hash=location.hash.slice(1).split('/');if(hash.length===3){const g=data.groups.findIndex(g=>g.id===hash[0]),s=Number(hash[1]),t=Number(hash[2]);if(g>=0&&data.groups[g].sessions[s]?.turns[t]){group=g;sample=s;turn=t;}}render();
