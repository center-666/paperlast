"""Measure one fixed 32-path stage with bounded eight-worker parallelism."""
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
import psutil
from experiment import MAIN, evaluate, parameters
from report import records
from control_model import HERE
from experiment import write_json


def run():
    names,cuts,_,_,_=records('confirm')
    thresholds=dict(zip(names,cuts.tolist()))
    nworkers=8
    jobs=[(2,0,scene,0,32,MAIN,parameters(),8,'original',thresholds) for scene in range(6)]
    proc=psutil.Process()
    peak=proc.memory_info().rss
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=nworkers) as pool:
        futures=[pool.submit(evaluate,job) for job in jobs]
        while any(not job.done() for job in futures):
            try:
                rss=proc.memory_info().rss+sum(child.memory_info().rss for child in proc.children(recursive=True))
                peak=max(peak,rss)
            except psutil.Error:
                pass
            time.sleep(.05)
        arrays=[future.result() for future in futures]
    seconds=time.perf_counter()-started
    result=dict(paths=len(jobs)*32,scenes=6,methods=len(MAIN),waveforms=2,workers=nworkers,
                wall_seconds=seconds,paths_per_second=len(jobs)*32/seconds,
                peak_rss_bytes=peak,peak_rss_MiB=peak/2**20,
                run='deterministic smoke repeats only; confirmation receipts unchanged')
    write_json(HERE/'tables/resource_probe.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
