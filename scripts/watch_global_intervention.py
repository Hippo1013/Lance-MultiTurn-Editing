#!/usr/bin/env python3
"""Local zero-model watcher. Long-poll events remotely; queue only material events.

The five-minute heartbeat is independent. No remote evidence is copied locally.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

REMOTE = '''import json,time,urllib.request
from pathlib import Path
root=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal/outputs/interventions/edival_global_t3_a2_v1')
token=(root/'scheduler/access.token').read_text().strip()
cursor=CURSOR
while True:
 try:
  req=urllib.request.Request('http://172.17.217.107:18879/watch?after='+str(cursor),headers={'Authorization':'Bearer '+token})
  with urllib.request.urlopen(req,timeout=60) as response: data=json.load(response)
  cursor=data['cursor']
  if data['events']: print(json.dumps(dict(cursor=cursor,counts=data['counts'],events=data['events'])),flush=True)
 except Exception as error:
  print(json.dumps(dict(connection_error=str(error),cursor=cursor)),flush=True);time.sleep(30)
'''


def watch(args):
    args.state.parent.mkdir(parents=True,exist_ok=True)
    state=json.loads(args.state.read_text()) if args.state.exists() else dict(cursor=0)
    while True:
        code=REMOTE.replace('CURSOR',str(state['cursor']))
        p=subprocess.Popen(['ssh','-o','ConnectTimeout=15','-o','ServerAliveInterval=30','a800_0','python3','-u','-'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        p.stdin.write(code);p.stdin.close()
        for line in p.stdout:
            event=json.loads(line)
            if 'connection_error' in event:
                print(json.dumps(event),flush=True)
                # Network faults get one wakeup; suppress identical persistent errors.
                signature='connection:'+event['connection_error']
            else:
                signature=str(event['cursor'])
                # Initial preparation is deliberately not a wakeup event.
                if not event.get('events'):continue
            if state.get('last_notified')==signature:continue
            message='整体干预watcher事件：'+json.dumps(event,ensure_ascii=False,separators=(',',':'))+'。按本聊天授权立即核对并处理；不要重采样。'
            result=subprocess.run(['codex','queue','--thread',args.thread,'--message',message],capture_output=True,text=True)
            print(json.dumps(dict(event=event,queue_exit=result.returncode,queue_output=(result.stdout+result.stderr)[-1000:])),flush=True)
            if result.returncode==0:
                state.update(cursor=event.get('cursor',state['cursor']),last_notified=signature)
                args.state.write_text(json.dumps(state)+'\n')
            if any(e.get('kind')=='validation_complete' for e in event.get('events',[])) and result.returncode==0:
                p.terminate();p.wait(timeout=10);return
        p.wait();time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thread',required=True);parser.add_argument('--state',type=Path,required=True)
    watch(parser.parse_args())
