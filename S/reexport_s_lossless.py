"""Lossless action export plus fresh replay against original recorded observations."""
import argparse
import json
import os
import shutil
from pathlib import Path
import numpy as np
from t_aligned_adapter import install
from s_environment import make_env
from aligned_export import record_actions,save_lossless

def one(job):
    batch_string,seed=job;batch=Path(batch_string)
    install(json.loads((batch/'adapted_model/contact_response_model.json').read_text()))
    name=f'seed_{seed}.npz'
    sources=[batch/'diagnostics/original_exports'/name,batch/'diagnostics/rejected_exports'/name,batch/'demos'/name]
    source=next(p for p in sources if p.exists())
    with np.load(source,allow_pickle=False) as d:
        meta=json.loads(str(d['metadata_json']));reference={k:d[k].copy() for k in d.files if k.startswith('obs/')}
    config=json.loads((batch/'run_config.json').read_text());steps=config['max_steps']
    raw=np.load(batch/'diagnostics'/f'{seed}_trajectory.npz');env=make_env(False);env.horizon=steps
    try:
        rec,node,_=record_actions(env,seed,meta['initial_yaw_deg'],raw['actions'],raw['tags'],steps,dtype=np.float64,
            heading_mode=meta.get('heading_mode',config.get('heading_mode','equivalent')))
        maximum=0.
        for key,expected in reference.items():
            actual=np.stack([o[key[4:]] for o in rec.obs]);maximum=max(maximum,float(np.max(abs(actual-expected))))
            np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=1e-5)
        meta.update(stable_steps=int(node.streak),final_iou=float(node.metrics['iou']),lossless_fresh_replay_verified=True)
        path=batch/'demos'/name
        if path.exists():
            backup=batch/'diagnostics/pre_lossless_exports';backup.mkdir(exist_ok=True)
            if not (backup/name).exists():shutil.copy2(path,backup/name)
        save_lossless(rec,path,meta)
        with np.load(path,allow_pickle=False) as saved:
            assert saved['actions'].dtype==np.float64 and np.array_equal(saved['actions'],raw['actions'])
        raw_yaw=float(node.metrics['yaw_error_degrees'])
        row=dict(seed=seed,steps=node.steps,final_iou=node.metrics['iou'],streak=int(node.streak),
            final_position_mm=float(1000*node.metrics['position_error']),final_yaw_error_deg=raw_yaw,
            final_yaw_error_mod180_deg=min(raw_yaw,180-raw_yaw),max_all_observation_error=maximum,
            action_dtype='float64',fresh_replay=True)
    except Exception as exc:row=dict(seed=seed,fresh_replay=False,error=repr(exc))
    finally:env.close()
    print(json.dumps(row),flush=True);return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('batch',type=Path);ap.add_argument('--workers',type=int,default=2);a=ap.parse_args()
    import csv
    with (a.batch/'summary.csv').open(newline='',encoding='utf-8') as f:seeds=[int(r['seed']) for r in csv.DictReader(f) if r['success']=='True']
    audits=[]
    def accept(row):
        audits.append(row);(a.batch/'lossless_replay_audit.json').write_text(json.dumps(sorted(audits,key=lambda r:r['seed']),indent=2))
    if a.workers==1:
        for seed in seeds:accept(one((str(a.batch),seed)))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor,as_completed
        for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:
            for future in as_completed([pool.submit(one,(str(a.batch),s)) for s in seeds]):accept(future.result())
    if not all(r['fresh_replay'] for r in audits):raise RuntimeError('Some source trajectories could not be independently reproduced')
    print('LOSSLESS_AUDIT_OK',len(audits),flush=True)

if __name__=='__main__':main()
