"""Launch grouped dynamic-goal Isaac methods with measured orchestration timing."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time
from controllers_final import METHODS

ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python',type=Path,default=Path('D:/CodexEgoVerseWork/i/python.exe'))
    parser.add_argument('--temp-dir',type=Path,default=Path('D:/CodexEgoVerseWork/temp'))
    parser.add_argument('--workers',type=int,choices=[1,2],default=2)
    parser.add_argument('--split',choices=['development','test'],default='test')
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=['smooth_correction','frozen','line_replan','abrupt_switch','nominal_reference','mean_replan'])
    parser.add_argument('--prefix-module',type=Path)
    parser.add_argument('--prefix-checkpoint',type=Path)
    parser.add_argument('--vision-predictions',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--capture-shift',action='store_true')
    args=parser.parse_args()
    if args.output is not None and args.output.name=='corrected4800_mild_clean' and (ROOT/'results/sim/inputs_corrected/deadline_shard_amendment.json').exists():
        if args.methods!=['vision_smooth'] or args.vision_predictions is None:
            raise ValueError('Deadline shard adapter applies only to the frozen corrected-mild vision condition')
        from run_sharded_corrected import run
        run(args)
        return
    output=(args.output or ROOT/'results/sim/corrected_reproduced'/args.split).absolute()
    python=args.python.absolute();temp=args.temp_dir.absolute()
    groups=[args.methods[i::args.workers] for i in range(args.workers)]
    commands=[]
    for methods in groups:
        if not methods:continue
        command=[str(python),'-u',str(Path(__file__).with_name('run_dynamic_corrected.py')),'--split',args.split,'--methods',*methods,'--output',str(output)]
        if args.capture_shift:command+=['--capture-shift']
        for flag,value in [('--prefix-module',args.prefix_module),('--prefix-checkpoint',args.prefix_checkpoint),('--vision-predictions',args.vision_predictions)]:
            if value:command+=[flag,str(value.absolute())]
        commands.append((methods,command))
    if args.dry_run:
        print(json.dumps({'workers':args.workers,'commands':[c for _,c in commands]},indent=2));return
    if not python.is_file() or not temp.is_dir():raise FileNotFoundError('Isaac interpreter or temporary directory missing')
    for method in args.methods:
        if (output/method).exists():raise FileExistsError(f'Method output already exists: {output/method}')
    output.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['TEMP']=env['TMP']=str(temp)
    env['PATH']=os.pathsep.join([str(python.parent),str(python.parent/'Library/bin'),env.get('PATH','')])
    label='_'.join(args.methods);start=time.perf_counter()
    report={'methods':args.methods,'workers':args.workers,'started_at_local':datetime.now().astimezone().isoformat(),'worker_results':[],'status':'running'}
    report_path=output/f'orchestration_{label}.json'
    report_path.write_text(json.dumps(report,indent=2))
    def run(methods,command):
        began=time.perf_counter();log=output/('run_'+'_'.join(methods)+'.log')
        with log.open('w',encoding='utf-8') as stream:
            child=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
        return {'methods':methods,'exit_code':child.returncode,'wall_seconds':time.perf_counter()-began,'start_offset_seconds':began-start,'end_offset_seconds':time.perf_counter()-start}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(run,methods,command) for methods,command in commands]
        for future in as_completed(futures):
            value=future.result();report['worker_results'].append(value)
            report_path.write_text(json.dumps(report,indent=2));print(json.dumps(value),flush=True)
    report.update(experiment_wall_seconds=time.perf_counter()-start,finished_at_local=datetime.now().astimezone().isoformat(),
        status='complete' if all(r['exit_code']==0 for r in report['worker_results']) else 'failed')
    report_path.write_text(json.dumps(report,indent=2))
    if report['status']!='complete':raise SystemExit(1)

if __name__=='__main__':main()
