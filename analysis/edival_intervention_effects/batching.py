"""One model owner, bounded ready-request batching, durable first-response evidence."""
from __future__ import annotations
import base64
from concurrent.futures import Future
import hashlib
import queue
import tempfile
from pathlib import Path
import threading
import time
from .common import *


def sampling_dict(params):
    # Preserve every explicitly effective field for request and batch binding.
    return {k:getattr(params,k) for k in ('temperature','max_tokens','min_tokens','top_p','top_k',
        'presence_penalty','frequency_penalty','repetition_penalty','seed','n','ignore_eos')}


def archive_messages(messages, output):
    result=[]
    for message in messages:
        content=message['content']
        if isinstance(content,list):
            parts=[]
            for item in content:
                if item['type']=='text': parts.append(dict(type='text',text=item['text']))
                elif item['type']=='image_url':
                    url=item['image_url']['url'];raw=base64.b64decode(url.split(',',1)[1],validate=True)
                    digest=hashlib.sha256(raw).hexdigest();p=Path(output)/'evidence/if_images'/f'{digest}.jpg'
                    p.parent.mkdir(parents=True,exist_ok=True)
                    fd,temporary=tempfile.mkstemp(prefix='.jpeg-',dir=p.parent)
                    try:
                        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
                        try:os.link(temporary,p)
                        except FileExistsError:check(p,digest)
                    finally:
                        os.unlink(temporary)
                    parts.append(dict(type='image_url',jpeg_sha256=digest,evidence_path=str(p),
                                      url_sha256=hashlib.sha256(url.encode()).hexdigest()))
                else: raise ValueError('Unsupported official message content')
            content=parts
        result.append(dict(role=message['role'],content=content))
    return result


def semantic_messages(messages):
    return [{**m,'content':[{k:v for k,v in x.items() if k not in ('evidence_path','encoding')}
             for x in m['content']] if isinstance(m['content'],list) else m['content']} for m in messages]


def restore_messages(messages):
    result=[]
    for m in messages:
        content=m['content']
        if isinstance(content,list):
            parts=[]
            for x in content:
                if x['type']=='text':parts.append(dict(type='text',text=x['text']))
                else:
                    check(x['evidence_path'],x['jpeg_sha256'])
                    url='data:image/jpeg;base64,'+base64.b64encode(actual(x['evidence_path']).read_bytes()).decode()
                    assert hashlib.sha256(url.encode()).hexdigest()==x['url_sha256']
                    parts.append(dict(type='image_url',image_url=dict(url=url)))
            content=parts
        result.append(dict(role=m['role'],content=content))
    return result


class BatchBroker:
    def __init__(self,llm,concurrency,output):
        if not 1<=concurrency<=32:raise ValueError('Concurrency must be within 1..32')
        self.llm,self.limit,self.output=llm,concurrency,Path(output)
        self.queue=queue.Queue()
        # A resumed shard shares this journal with its pilot and previous process.
        existing=[int(p.name.split('.')[0]) for p in (self.output/'batches').glob('*.json') if p.name.split('.')[0].isdigit()]
        self.sequence=max(existing,default=-1)+1;self.events=[];self.fatal=None
        self.thread=threading.Thread(target=self._run,name='single-judge-owner',daemon=True)
        self.thread.start()

    def submit(self,messages,params,request):
        f=Future()
        if self.fatal is not None:f.set_exception(RuntimeError(self.fatal));return f
        self.queue.put((messages,params,request,f));return f

    def _run(self):
        while True:
            first=self.queue.get()
            if first is None:return
            batch=[first];deadline=time.monotonic()+.010
            while len(batch)<self.limit:
                try:
                    item=self.queue.get(timeout=max(0,deadline-time.monotonic()))
                    if item is None:raise RuntimeError('Broker stopped with pending work')
                    batch.append(item)
                except queue.Empty:break
            if self.fatal is not None:
                for *_,f in batch:f.set_exception(RuntimeError(self.fatal))
                continue
            bid=f'{self.sequence:07d}';self.sequence+=1
            folder=self.output/'batches';folder.mkdir(parents=True,exist_ok=True)
            request=dict(batch_id=bid,concurrency=self.limit,size=len(batch),submitted_at=now(),
                         requests=[x[2] for x in batch],sampling=[sampling_dict(x[1]) for x in batch])
            try:
                write(folder/f'{bid}.submitted.json',request)
                start=time.monotonic()
                if len(batch)==1:
                    results=self.llm.chat(messages=batch[0][0],sampling_params=batch[0][1],use_tqdm=False)
                else:
                    results=self.llm.chat(messages=[x[0] for x in batch],
                                          sampling_params=[x[1] for x in batch],use_tqdm=False)
                if len(results)!=len(batch):raise RuntimeError('Judge batch response count differs')
                ids=[int(r.request_id) for r in results if hasattr(r,'request_id')]
                if ids and (len(ids)!=len(batch) or ids!=sorted(set(ids))):
                    raise RuntimeError('Judge returned reordered or duplicate request IDs')
                values=[serialize_output(r) for r in results]
                if any(not v['response'].strip() for v in values):raise RuntimeError('Empty actual judge response')
                receipt=dict(**request,status='passed',seconds=time.monotonic()-start,
                             completed_at=now(),outputs=values)
                path=folder/f'{bid}.json';write(path,receipt)
                self.events.append(dict(size=len(batch),seconds=receipt['seconds']))
                for i,(item,value) in enumerate(zip(batch,values)):
                    item[3].set_result((results[i],dict(path=str(path),sha256=sha(path),index=i,
                                                       batch_id=bid,size=len(batch))))
            except BaseException as exc:
                self.fatal=f'{type(exc).__name__}: {exc}'
                write(folder/f'{bid}.failure.json',dict(**request,status='failed',error=self.fatal))
                for *_,f in batch:
                    if not f.done():f.set_exception(RuntimeError(self.fatal))

    def close(self):
        self.queue.put(None);self.thread.join(timeout=60)
        if self.thread.is_alive():raise RuntimeError('Judge owner thread did not exit')


class PreservedTrace:
    def __init__(self,broker,output,key):
        self.broker,self.output,self.key=broker,Path(output),key
        self.folder=self.output/'calls'/key;self.calls=[];self.errors=[]
        self.folder.mkdir(parents=True,exist_ok=True)

    def chat(self,**kwargs):
        number=len(self.calls);messages=archive_messages(kwargs['messages'],self.output)
        params=kwargs['sampling_params'];sampling=sampling_dict(params)
        fp=identity(dict(messages=semantic_messages(messages),sampling=sampling))
        path=self.folder/f'{number:04d}.json';submitted=self.folder/f'{number:04d}.submitted.json'
        evidence=dict(key=self.key,call_index=number,messages=messages,sampling=sampling,
                      request_identity=fp,submitted_at=now())
        try:
            if path.exists():
                call=read(path)
                if call['request_identity']!=fp or call['status']!='passed':raise RuntimeError('Cached first response identity differs')
                check(call['batch']['path'],call['batch']['sha256'])
                response=response_object(call)
            else:
                if submitted.exists():
                    old=read(submitted)
                    if old['request_identity']!=fp:raise RuntimeError('Pending request identity differs')
                    # Recover a completed model batch before considering the call unresolved.
                    matches=[]
                    for bp in sorted((self.broker.output/'batches').glob('*.json')):
                        if bp.name.endswith(('.submitted.json','.failure.json')):continue
                        br=read(bp)
                        for j,req in enumerate(br['requests']):
                            if req.get('key')==self.key and req.get('call_index')==number and req.get('request_identity')==fp:
                                matches.append((bp,br,j))
                    if len(matches)!=1:raise RuntimeError('UNRESOLVED: submitted request without one durable first response')
                    bp,br,j=matches[0];value=br['outputs'][j]
                    call=dict(**old,**value,status='passed',batch=dict(path=str(bp),sha256=sha(bp),
                        index=j,batch_id=br['batch_id'],size=br['size']),recovered_at=now())
                    write(path,call);response=response_object(value)
                else:
                    write(submitted,evidence)
                    response,batch=self.broker.submit(kwargs['messages'],params,
                        dict(key=self.key,call_index=number,request_identity=fp)).result()
                    call=dict(**evidence,**serialize_output(response),status='passed',batch=batch,completed_at=now())
                    write(path,call)
            self.calls.append(call);return [response]
        except BaseException as exc:
            self.errors.append(f'{type(exc).__name__}: {exc}');raise
