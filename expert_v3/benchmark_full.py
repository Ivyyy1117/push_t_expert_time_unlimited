"""Paired T/S benchmark. Each case runs in a fresh process: S patches never leak to T."""
import argparse,csv,hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'S')]


def one(job):
    import numpy as np
    shape,arm,seed,angle,batch,steps=job
    out=Path(batch)/shape/arm/str(seed);out.mkdir(parents=True,exist_ok=False)
    row=dict(shape=shape,arm=arm,seed=seed,angle=angle,success=False)
    env=None
    try:
        model_dir=ROOT/'config'
        if shape=='S':
            from t_aligned_adapter import install
            model_dir=Path(batch)/'s_model';model=json.loads((model_dir/'contact_response_model.json').read_text());install(model)
            from s_environment import make_env
            env=make_env(False)
        else:
            from dataset import make_env
            env=make_env(False,steps)
            model=json.loads((model_dir/'contact_response_model.json').read_text())
        env.horizon=steps;env.expert_step_limit=steps
        import forward_expert as fw
        import rotation_controller as rc
        import baseline
        from dataset import DemoRecorder,exact_yaw_reset,reseed
        from s_heading_mode import configure
        # Directed S evaluation: same fixed target and yaw criterion in ALL arms.
        if shape=='S':configure(env,'directed')
        def reset():return exact_yaw_reset(env,seed,angle,reseed)
        reset()
        rotation_seed=rc.ArcRotation(env).response.copy()
        original_continuous=rc.ContinuousRotation;original_arc=rc.ArcRotation
        if arm=='merged':
            from unified_rotation import UnifiedRotation
            class Continuous(UnifiedRotation):
                def __init__(self,env,**kw):super().__init__(env,configuration='continuous',response_seed=original_continuous(env).response,**kw)
            class Arc(UnifiedRotation):
                def __init__(self,env,**kw):super().__init__(env,configuration='arc',response_seed=original_arc(env).response,**kw)
            rc.ContinuousRotation=baseline.ContinuousRotation=Continuous
            rc.ArcRotation=baseline.ArcRotation=Arc
        args=SimpleNamespace(rotation_model=str(model_dir/'contact_model.json'),response_model=str(model_dir/'contact_response_model.json'),max_steps=steps)
        r=fw.Runner(env,reset,10,steps)
        if arm in ('baseline','merged'):
            records=[]
            def factory():
                rec=DemoRecorder();records.append(rec);return rec
            r.recorder_factory=factory
            init,final,best,win,_,events,reason=fw.run_forward(r,args,angle,model)
            node=win or r.node(True);rec=records[0]
        else:
            if arm == 'v3':
                from task_manager import run
            elif arm.endswith('_staged'):
                from scheduler_staged import run
            else:
                from scheduler import run
            node,rec,events,reason=run(r,args,angle,model,rotation_seed,goal_deg=12. if '12' in arm else 2.5)
        (out/'transitions.json').write_text(json.dumps(getattr(r,'v3_transitions',[]),indent=2))
        (out/'contact_reports.json').write_text(json.dumps(getattr(r,'v3_contact_reports',[]),indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v)))
        success=r.reached()
        (out/'recovery_events.json').write_text(json.dumps(getattr(r,'v3_recovery_events',[]),indent=2))
        actions=np.asarray(node.actions,np.float64)
        if len(rec.obs)!=len(actions)+1:raise AssertionError('Recorder alignment')
        obs_hash=hashlib.sha256()
        for obs in rec.obs:
            for key in sorted(obs):obs_hash.update(np.asarray(obs[key]).tobytes())
        row.update(success=bool(success),steps=node.steps,reason=reason,final_iou=float(node.metrics['iou']),
            position_mm=float(node.metrics['position_error']*1000),yaw_deg=float(node.metrics['yaw_error_degrees']),
            action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),observation_sha256=obs_hash.hexdigest(),
            initial_angle=angle,events=len(events))
        (out/'events.json').write_text(json.dumps(events,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v)))
        with (out/'trace.csv').open('w',newline='') as f:
            if node.trace:
                w=csv.DictWriter(f,fieldnames=list(node.trace[0]));w.writeheader();w.writerows(node.trace)
        np.savez_compressed(out/'trajectory.npz',actions=actions,tags=np.asarray(node.tags),final_signature=node.sig)
        if success:
            from aligned_export import save_lossless
            save_lossless(rec,out/'demo.npz',dict(shape=shape,strategy=arm,seed=seed,initial_yaw_deg=angle,stable_steps=node.streak,heading_mode='directed' if shape=='S' else 'original'))
            # Recreate the environment, compare every numeric observation after every action.
            env.close()
            if shape=='S':
                from s_environment import make_env
                env=make_env(False);configure(env,'directed')
            else:
                from dataset import make_env
                env=make_env(False,steps)
            env.horizon=steps;env.expert_step_limit=steps
            obs=reset();streak=0;maximum=0.
            for i in range(len(actions)+1):
                if i:
                    obs,_,_,_=env.step(actions[i-1]);streak=streak+1 if fw.ok(env.task_metrics(),env) else 0
                for key in rec.obs[i]:
                    actual=np.asarray(obs[key]);expected=rec.obs[i][key]
                    maximum=max(maximum,float(np.max(abs(actual-expected))))
                    np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-5)
            assert streak>=10 and obs['robot0_eef_pos'][2]>=.895
            row.update(fresh_replay=True,max_observation_error=maximum)
    except Exception as exc:
        row.update(success=False,error=repr(exc));(out/'error.txt').write_text(traceback.format_exc())
    finally:
        if env is not None:env.close()
    (out/'result.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job');ap.add_argument('--output',type=Path);ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--max-steps',type=int,default=2000);ap.add_argument('--suite',choices=['smoke','full'],default='full')
    ap.add_argument('--arms',nargs='+',default=['baseline','v3'])
    ap.add_argument('--reference-baseline',type=Path,help='Reuse a completed paired baseline with identical source/model hashes')
    a=ap.parse_args()
    if a.job:one(json.loads(a.job));return
    if a.reference_baseline:a.arms=[arm for arm in a.arms if arm!='baseline']
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    import shutil
    snapshot=out/'code_snapshot';snapshot.mkdir()
    hashes={}
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source,snapshot/source.name);hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    dependencies={}
    for folder in ('src','S','config'):
        for source in (ROOT/folder).glob('*'):
            if source.suffix in ('.py','.json'):
                dependencies[str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'dependency_hashes.json').write_text(json.dumps(dependencies,indent=2))
    from t_aligned_adapter import build_model
    build_model(out/'s_model')
    cases=[(42000,10.),(42001,-10.),(42002,35.),(42003,-35.)]
    from s_heading_mode import directed_cases
    cases+=directed_cases() if a.suite=='full' else [(10208,120.),(10220,180.)]
    jobs=[(shape,arm,s,angle,str(out),a.max_steps) for s,angle in cases for shape in ('T','S') for arm in a.arms]
    manifest=dict(cases=cases,arms=a.arms,shapes=['T','S'],max_steps=a.max_steps,jobs=len(jobs),s_heading='directed_5deg')
    if a.reference_baseline:
        reference=a.reference_baseline.resolve()
        previous=json.loads((reference/'dependency_hashes.json').read_text())
        if previous!=dependencies:raise ValueError('Baseline source/model hash mismatch')
        previous_manifest=json.loads((reference/'manifest.json').read_text())
        if previous_manifest['cases']!=[list(case) for case in cases] or previous_manifest['max_steps']!=a.max_steps:
            raise ValueError('Baseline case/budget mismatch')
        previous_rows=list(csv.DictReader((reference/'summary.csv').open()))
        baseline_rows=[row for row in previous_rows if row['arm']=='baseline']
        if len(baseline_rows)!=2*len(cases) or any(row.get('error') for row in baseline_rows):
            raise ValueError('Incomplete baseline')
        manifest['reference_baseline']=str(reference)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    from concurrent.futures import ThreadPoolExecutor,as_completed
    process_env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):process_env[key]='1'
    def worker(job):
        shape,arm,seed,*_=job
        log=out/f'{shape}_{arm}_{seed}.log'
        with log.open('w') as f:
            result=subprocess.run([sys.executable,'-u',__file__,'--job',json.dumps(job)],stdout=f,stderr=subprocess.STDOUT,env=process_env)
        path=out/shape/arm/str(seed)/'result.json'
        if not path.exists():raise RuntimeError(f'Worker failed {job}: {log}')
        return json.loads(path.read_text())
    rows=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(worker,job) for job in jobs]):
            row=future.result();rows.append(row)
            fields=sorted(set().union(*(r.keys() for r in rows)))
            with (out/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            print(f'{len(rows)}/{len(jobs)} '+json.dumps(row),flush=True)
    if any('error' in row for row in rows):raise RuntimeError('Worker errors: inspect summary.csv')
    print('FINISHED',flush=True)


if __name__=='__main__':main()


