"""Run upstream forward expert on S through an isolated shape-data adapter."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from t_aligned_adapter import build_model,install,verify
from s_environment import make_env

ROOT=Path(__file__).resolve().parent

def run_one(job):
    seed,angle,out_string,steps,video,heading_mode=job
    out=Path(out_string);models=out/'adapted_model'
    model=json.loads((models/'contact_response_model.json').read_text());install(model)
    from dataset import reseed,exact_yaw_reset,Video
    from forward_expert import Runner,run_forward
    import imageio.v2 as imageio
    args=SimpleNamespace(rotation_model=str(models/'contact_model.json'),response_model=str(models/'contact_response_model.json'),
        camera='agentview',width=640,height=480,max_steps=steps)
    env=make_env(video);env.horizon=steps;env.expert_step_limit=steps
    from s_heading_mode import configure,reset as heading_reset
    configure(env,heading_mode)
    row=dict(seed=seed,angle_deg=angle,heading_mode=heading_mode,success=False,steps=0)
    try:
        def reset():
            return heading_reset(env,seed,angle,heading_mode)
        r=Runner(env,reset,10,steps)
        init,final,best,win,rec,logs,reason=run_forward(r,args,angle,model)
        row.update(initial_controller_yaw_error_deg=float(abs(np.rad2deg(init.q[2]))),
            initial_raw_yaw_error_deg=float(init.metrics['yaw_error_degrees']))
        selected=win or r.node(True);count=selected.steps
        row.update(success=bool(win is not None),steps=count,final_iou=selected.metrics['iou'],
            best_iou=max(best.metrics['iou'],selected.metrics['iou']),final_position_mm=1000*selected.metrics['position_error'],
            final_yaw_error_deg=selected.metrics['yaw_error_degrees'],stop_reason=reason,corrections=len(logs),
            method='baseline' if win is not None and win.steps<=final.steps else 'forward_loop')
        # No planning rollbacks. Replay is solely independent export validation.
        if win is not None:
            expected=selected.sig.copy();expected_streak=selected.streak
            obs=reset();streak=0
            for a in selected.actions:
                obs,_,_,_=env.step(np.asarray(a,float));streak=streak+1 if env._check_success() else 0
            from forward_expert import signature
            np.testing.assert_allclose(signature(env,obs),expected,atol=2e-5,rtol=1e-5)
            if streak<10 or float(obs['robot0_eef_pos'][2])<.895:raise RuntimeError('Stable-success replay mismatch')
            # Preserve exactly the upstream actions instead of rounding on export.
            from aligned_export import save_lossless
            export_node=selected
            path=out/'demos'/f'seed_{seed}.npz'
            save_lossless(rec,path,dict(shape='S',strategy='upstream_T_forward_on_S',seed=seed,initial_yaw_deg=angle,
                steps=count,action_dim=7,control_hz=20,stable_steps=int(export_node.streak),replay_verified=True,
                heading_mode=heading_mode,directed_heading_tolerance_deg=5. if heading_mode=='directed' else None,
                export_precision='float64_as_executed',final_iou=float(export_node.metrics['iou']),
                model_sha256=hashlib.sha256((models/'contact_response_model.json').read_bytes()).hexdigest()))
            row['demo_path']=str(path)
        diagnostics=out/'diagnostics';diagnostics.mkdir(exist_ok=True)
        with (diagnostics/f'{seed}_trace.csv').open('w',newline='',encoding='utf-8') as f:
            if selected.trace:
                w=csv.DictWriter(f,fieldnames=list(selected.trace[0]));w.writeheader();w.writerows(selected.trace)
        (diagnostics/f'{seed}_corrections.json').write_text(json.dumps(logs,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
        np.savez_compressed(diagnostics/f'{seed}_trajectory.npz',actions=np.asarray(selected.actions),
            tags=np.asarray(selected.tags),metadata_json=np.array(json.dumps(dict(seed=seed,angle_deg=angle,success=row['success']))))
        if video:
            path=out/'videos'/f'seed_{seed}_{"success" if win is not None else "failure"}.mp4'
            movie=Video(path,env,args)
            try:r.replay_video(selected,lambda t,m,tag,ok:movie.append(f'S seed {seed}',t,m,*tag,ok))
            finally:movie.close()
            reader=imageio.get_reader(path)
            try:
                frames=reader.count_frames();assert frames==count+1;reader.get_data(0);reader.get_data(frames-1)
            finally:reader.close()
            row.update(video_path=str(path),video_frames=frames)
    except Exception as exc:
        row.update(success=False,error=repr(exc));print('ERROR',seed,repr(exc),flush=True)
    finally:env.close()
    (out/'diagnostics'/f'{seed}_summary.json').write_text(json.dumps(row,indent=2))
    print(json.dumps(row),flush=True);return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--suite',choices=['regression','wide24','directed24'],default='regression')
    ap.add_argument('--heading-mode',choices=['equivalent','directed'],default=None)
    ap.add_argument('--max-steps',type=int,default=1000);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--video-count',type=int,default=4);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();out=a.output
    heading_mode=a.heading_mode or ('directed' if a.suite=='directed24' else 'equivalent')
    if out.exists():raise FileExistsError(out)
    for folder in ['diagnostics','demos','videos']:(out/folder).mkdir(parents=True)
    model=build_model(out/'adapted_model')
    install(model);checks=verify()
    if a.suite=='regression':cases=[(42000,10.),(42001,-10.),(42002,35.),(42003,-35.)]
    elif a.suite=='wide24':
        from collection import wide_cases
        cases=wide_cases(9200,4,20261132)
    else:
        from s_heading_mode import directed_cases
        cases=directed_cases()
    indices=np.linspace(0,len(cases)-1,min(a.video_count,len(cases)),dtype=int) if a.video_count else []
    selected={cases[int(i)][0] for i in indices}
    config=dict(suite=a.suite,heading_mode=heading_mode,directed_heading_tolerance_deg=5.,max_steps=a.max_steps,workers=a.workers,cases=cases,checks=checks,
        algorithm_source='unchanged upstream src/forward_expert.py, baseline.py, contact_planner.py, joint_lookahead.py and rotation_controller.py',
        shape_specific_differences=['S outline and COM','measured S contact positions and responses','no unmeasured T-only extrapolated contacts',heading_mode+' target heading; physical scene unchanged'],
        model_normalization=model['normalization'],adapter_sha256=hashlib.sha256((ROOT/'t_aligned_adapter.py').read_bytes()).hexdigest())
    (out/'run_config.json').write_text(json.dumps(config,indent=2));rows=[]
    jobs=[(s,x,str(out),a.max_steps,s in selected,heading_mode) for s,x in cases]
    def accept(row):
        rows.append(row);fields=sorted(set().union(*(r.keys() for r in rows)))
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(sorted(rows,key=lambda r:r['seed']))
    if a.workers==1:
        for job in jobs:accept(run_one(job))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor,as_completed
        for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:
            for future in as_completed([pool.submit(run_one,j) for j in jobs]):accept(future.result())
    print('FINISHED',sum(r['success'] for r in rows),'/',len(rows),flush=True)

if __name__=='__main__':main()
