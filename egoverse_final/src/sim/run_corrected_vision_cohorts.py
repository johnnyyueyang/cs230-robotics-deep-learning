"""Run selected frozen correction-study conditions with explicitly bounded Isaac workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
CONDITIONS=['static_mild_clean','corrected4800_mild_clean','static_broad_clean','corrected4800_broad_clean','static_broad_hue','corrected4800_broad_hue']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions-manifest',type=Path,required=True,help='JSON object mapping each condition name to its frozen NPZ path')
    p.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=CONDITIONS)
    p.add_argument('--output',type=Path,default=ROOT/'results/sim/corrected_test')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();predictions=json.loads(a.predictions_manifest.read_text());assert set(a.conditions)<=set(predictions)
    commands=[]
    for condition in a.conditions:
        path=Path(predictions[condition]).resolve();assert path.is_file(),path
        commands.append((condition,[sys.executable,str(Path(__file__).with_name('run_experiment_corrected.py')),'--split','test','--workers','1','--methods','vision_smooth','--vision-predictions',str(path),'--output',str(a.output/condition)]))
        if (a.output/condition).exists():raise FileExistsError(a.output/condition)
    if a.dry_run:print(json.dumps(dict(commands),indent=2));return
    a.output.mkdir(parents=True,exist_ok=True);began=time.perf_counter()
    result={'started_at_local':datetime.now().astimezone().isoformat(),'workers':a.workers,'conditions':a.conditions,'worker_results':[],'status':'running'}
    dest=a.output/'vision_orchestration.json';dest.write_text(json.dumps(result,indent=2))
    def launch(condition,command):
        start=time.perf_counter();log=a.output/f'launcher_{condition}.log'
        with log.open('w',encoding='utf-8') as stream:child=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=False)
        return {'condition':condition,'exit_code':child.returncode,'wall_seconds':time.perf_counter()-start,'start_offset_seconds':start-began,'end_offset_seconds':time.perf_counter()-began}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(launch,c,cmd) for c,cmd in commands]
        for f in as_completed(futures):
            record=f.result();result['worker_results'].append(record);dest.write_text(json.dumps(result,indent=2));print(json.dumps(record),flush=True)
    result.update(finished_at_local=datetime.now().astimezone().isoformat(),wall_seconds=time.perf_counter()-began,status='complete' if all(r['exit_code']==0 for r in result['worker_results']) else 'failed')
    dest.write_text(json.dumps(result,indent=2));assert result['status']=='complete'


if __name__=='__main__':main()
