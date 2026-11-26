"""Small physical contact sweep for S. No T calibration or T expert is used."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from s_environment import make_env, contacts, SHAPE
from dataset import exact_yaw_reset, reseed
from rotation_controller import RepositioningPushTExpert

ROOT=Path(__file__).resolve().parent

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=7200)
    ap.add_argument('--angle',type=float,default=10)
    ap.add_argument('--render',action='store_true')
    ap.add_argument('--trials',type=int,default=6)
    a=ap.parse_args()
    out=ROOT/'results'/f'seed_{a.seed}_angle_{a.angle:g}'
    out.mkdir(parents=True,exist_ok=True)
    env=make_env(a.render)
    records=[]
    try:
        candidates=contacts()
        for idx,(point,normal) in enumerate(candidates[:a.trials]):
            obs=exact_yaw_reset(env,a.seed,a.angle,reseed)
            initial=env.sim.data.body_xpos[env.cube_body_id].copy()
            initial_metrics=env.task_metrics()
            R=env.sim.data.body_xmat[env.cube_body_id].reshape(3,3)[:2,:2]
            n=R@normal; contact=initial[:2]+R@point
            wrist=RepositioningPushTExpert.wrist_rotation(SimpleNamespace(environment=env),n)
            actions=[]; rows=[]
            def step(action):
                nonlocal obs
                obs,_,_,_=env.step(action)
                actions.append(action.copy()); rows.append(env.task_metrics())
            def move(target,steps):
                for _ in range(steps):
                    eef=np.asarray(obs['robot0_eef_pos'])
                    cur=env.sim.data.site_xmat[env.robots[0].eef_site_id['right']].reshape(3,3)
                    rot=np.clip(Rotation.from_matrix(wrist@cur.T).as_rotvec()/.5,-.5,.5)
                    step(np.r_[np.clip((target-eef)*18,-.65,.65),rot,1.])
                    if np.linalg.norm(target-eef)<.006: break
            for _ in range(24): step(np.r_[np.zeros(6),1.])
            move(np.r_[contact-.024*n,.91],60)
            move(np.r_[contact-.024*n,.824],45)
            approach_error=float(np.linalg.norm(obs['robot0_eef_pos']-np.r_[contact-.024*n,.824]))
            if approach_error<.012:
                for _ in range(45):
                    if not all(env.task_metrics()[k] for k in ('upright','on_table')): break
                    action=np.r_[n*.24,np.clip((.824-obs['robot0_eef_pos'][2])*18,-.25,.25),np.zeros(3),1.]
                    step(action)
            eef=np.asarray(obs['robot0_eef_pos'])
            move(np.r_[eef[:2]-.016*n,eef[2]],15)
            move(np.r_[obs['robot0_eef_pos'][:2],.95],40)
            final=env.task_metrics()
            displacement=float(np.linalg.norm(env.sim.data.body_xpos[env.cube_body_id,:2]-initial[:2]))
            rec=dict(trial=idx,local_point=point.tolist(),inward_normal=normal.tolist(),
                initial=initial_metrics,final=final,steps=len(actions),
                approach_error_m=approach_error,object_displacement_m=displacement,
                best_iou=max(r['iou'] for r in rows),status='exploratory_unvalidated')
            records.append(rec)
            np.savez_compressed(out/f'trial_{idx}.npz',actions=actions,iou=[r['iou'] for r in rows])
            print(json.dumps(rec),flush=True)
            if a.render:
                import imageio.v3 as iio
                frame=env.sim.render(width=640,height=480,camera_name='agentview')[::-1]
                iio.imwrite(out/f'trial_{idx}_final.png',frame)
        summary=dict(shape='S',area_m2=SHAPE.area,seed=a.seed,angle=a.angle,
            strategy='physical_contact_sweep_without_T_calibration',trials=records,
            note='Exploratory action traces, not validated expert demonstrations.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    finally: env.close()

if __name__=='__main__': run()
