#!/usr/bin/env python3
"""Native CPU detector service; configuration and listener adaptation only."""
import sys,os,time
from pathlib import Path
from quality_scoring import read,write
c=read(sys.argv[1]);os.environ['CUDA_VISIBLE_DEVICES']=''
import quality_native_pilot as pilot
pilot.RUN=Path(c['run'])/'detector'/str(time.time_ns());write(pilot.RUN/'auxiliary-models.json',read(c['auxiliary_models']));pilot.SOURCES=Path(c['sources'])
import quality_native_metrics as metrics
metrics.MODEL_ROOT=Path(c['metric_models'])
import quality_native_mice_service as service
# The native service wrapper binds its original 38384 port; config refers to that port.
sys.argv=['quality_native_mice_service','detector'];service.main()
