"""Repair only generated exports; preserve originals and audit fresh replay."""
import argparse
import json
import shutil
import os
from pathlib import Path
import numpy as np
from t_aligned_adapter import install
from s_environment import make_env
from aligned_export import record_actions

def export_one(job):
    batch_string,path_string=job
    batch=Path(batch_string);path=Path(path_string)
    model=json.loads((batch/'adapted_model/contact_response_model.json').read_text());install(model)
    try:
        with np.load(path,allow_pickle=False) as d:meta=json.loads(str(d['metadata_json']))
        seed=meta['seed'];angle=meta['initial_yaw_deg'];raw=np.load(batch/'diagnostics'/f'{seed}_trajectory.npz')
        env=make_env(False);env.horizon=1000
        try:
            rec,node,_=record_actions(env,seed,angle,raw['actions'],raw['tags'],1000)
            meta.update(export_precision='float32_executed_and_recorded',stable_steps=int(node.streak),
                final_iou=float(node.metrics['iou']),saved_precision_replay_verified=True)
            backup=batch/'diagnostics'/'original_exports';backup.mkdir(exist_ok=True)
            if not (backup/path.name).exists():shutil.copy2(path,backup/path.name)
            rec.save(path,meta)
        finally:env.close()
        # Independent fresh instance, using exactly what is now saved on disk.
        with np.load(path,allow_pickle=False) as d:
            tags=list(zip(d['stage'].tolist(),d['phase'].tolist()));env=make_env(False);env.horizon=1000
            try:
                observed,check,_=record_actions(env,seed,angle,d['actions'],tags,1000)
                maximum=0.
                for key in d.files:
                    if key.startswith('obs/'):
                        actual=np.stack([o[key[4:]] for o in observed.obs]);maximum=max(maximum,float(np.max(abs(actual-d[key]))))
                        np.testing.assert_allclose(actual,d[key],atol=2e-5,rtol=1e-5)
                row=dict(seed=seed,steps=check.steps,final_iou=check.metrics['iou'],streak=int(check.streak),
                    final_position_mm=float(check.metrics['position_error']*1000),
                    final_yaw_error_deg=float(check.metrics['yaw_error_degrees']),
                    final_yaw_error_mod180_deg=float(min(check.metrics['yaw_error_degrees'],180-check.metrics['yaw_error_degrees'])),
                    max_all_observation_error=maximum,fresh_replay=True)
                print(json.dumps(row),flush=True)
            finally:env.close()
        return row
    except Exception as exc:
        row=dict(seed=int(path.stem.split('_')[-1]),fresh_replay=False,error=repr(exc))
        # Keep unverified files recoverably outside the successful-demo directory.
        rejected=batch/'diagnostics'/'rejected_exports';rejected.mkdir(exist_ok=True)
        if path.exists():
            assert path.resolve().parent==(batch/'demos').resolve()
            path.rename(rejected/path.name)
        print(json.dumps(row),flush=True);return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('batch',type=Path);ap.add_argument('--workers',type=int,default=1);a=ap.parse_args()
    jobs=[(str(a.batch),str(p)) for p in sorted((a.batch/'demos').glob('*.npz'))];audits=[]
    def accept(row):
        audits.append(row);(a.batch/'independent_replay_audit.json').write_text(json.dumps(sorted(audits,key=lambda r:r['seed']),indent=2))
    if a.workers==1:
        for job in jobs:accept(export_one(job))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor,as_completed
        for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:
            for future in as_completed([pool.submit(export_one,j) for j in jobs]):accept(future.result())
    print('REEXPORTED_AND_AUDITED',len(audits),flush=True)

if __name__=='__main__':main()
