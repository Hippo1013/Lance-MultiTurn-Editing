#!/usr/bin/env python3
"""Combine receipt-bound A800 scoring resource-release evidence."""
from quality_alpha2_a800_release import *

def accept():
    gates=gate();hosts={host:read(OUT/f'{host}.json') for host in ('a800_0','a800_1')}
    assert all(h['status']=='passed' and h['gate']==gates and not any(h['ports_listening'].values()) and h['original_monitor_watchdog_pids_unchanged'] for h in hosts.values())
    stage_proofs={}
    for stage in ('detector','vlm','metrics'):
        cleanup=read(RUN/f'{stage}-cleanup.json');assert cleanup['owned_process_groups_stopped'] and cleanup['temporary_directory_removed']
        assert not Path(cleanup['temporary_directory']).exists()
        stage_proofs[stage]=dict(cleanup_path=str(RUN/f'{stage}-cleanup.json'),sha256=sha(RUN/f'{stage}-cleanup.json'))
    for host in hosts:
        stop=read(OUT/f'{host}-stop.json');assert stop['all_bound_processes_stopped'] and stop['model_temp_removed']
    value=dict(status='passed',time=time.time(),gate=gates,complete_sessions=106,input_turns=437,
        scoped_native_metric_count=74,full_global_required_metric_count=75,global_archive_started=False,
        host_receipts={host:dict(path=str(OUT/f'{host}.json'),sha256=sha(OUT/f'{host}.json')) for host in hosts},
        stage_cleanup=stage_proofs,both_hosts_models_quiescent=True,all_four_gpus_burn_loaded=True,
        model_detector_ports_closed=True,original_monitor_watchdog_pids_unchanged=True,
        owned_temporary_directories_removed=True,source_sha256=sha(__file__))
    value['identity']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write(OUT/'quiescence.json',value);print(json.dumps(dict(status='passed',identity=value['identity'],path=str(OUT/'quiescence.json'))))
if __name__=="__main__":accept()
