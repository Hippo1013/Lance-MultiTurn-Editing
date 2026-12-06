#!/usr/bin/env python3
"""Local-scope effects entrypoint; legacy seven-condition defaults remain intact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analysis.edival_intervention_effects import common
from lance_mice.local_intervention import conditions
common.RUN='edival_local_t3_a2_v1_effects_v1'
common.DEFAULT_OUTPUT=common.PROJECT/'outputs/intervention_effects'/common.RUN
common.CONDITIONS=tuple(conditions())

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='transfer':
        import runpy
        sys.argv.pop(1)
        runpy.run_module('analysis.edival_intervention_effects.transfer',run_name='__main__')
    elif len(sys.argv)>1 and sys.argv[1]=='benchmark':
        from analysis.edival_intervention_effects.local import qualify_main
        qualify_main()
    else:
        from analysis.edival_intervention_effects.cli import main
        main()
