"""Run the rotation frontier validation stages from the public anchor."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('theory','platform','design','smoke','development','confirm','sensitivity','report','verify','all'))
    parser.add_argument('--cache',type=Path,default=Path(tempfile.gettempdir())/'p1_rotation_frontier_cache')
    parser.add_argument('--batch',type=int,default=32,choices=(16,32,64))
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    stages=('theory','platform','design','smoke','development','confirm','sensitivity','report','verify') if args.stage=='all' else (args.stage,)
    for stage in stages:
        if stage in ('theory','platform','design'):
            import importlib
            module=importlib.import_module({'theory':'theory_audit','platform':'platform_audit','design':'design_objective'}[stage])
            module.run()
            if stage=='theory':
                import geometry_checks
                geometry_checks.run()
        elif stage in ('smoke','development','confirm'):
            from experiment import run
            run(stage,args.cache,args.workers,args.batch)
        else:
            import importlib
            importlib.import_module(stage).run(args.cache,args.workers,args.batch)


if __name__=='__main__':
    main()
