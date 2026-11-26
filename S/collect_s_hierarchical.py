"""Change S stage ordering only: initial rotation, translation, yaw recovery."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import collect_s_rotation as rotation
import collect_s_forward as forward
from calibrate_s import pose,atomic_json
from rotation_contacts import coverage
from s_environment import make_env

ROOT=Path(__file__).resolve().parent
NEAR_ROTATION=rotation.rotation_needed
ACTIVE=False

def needed(p,yaw,goal,heading):
    return ACTIVE or NEAR_ROTATION(p,yaw,goal,heading)

class HierarchicalEpisode(rotation.RotationEpisode):
    def reset(self):
        super().reset()
        p,yaw=pose(self.env)
        degrees=abs(np.rad2deg(rotation.angle_error(yaw,self.env.target_yaw)))
        self.rotation_active=degrees>=15.
        self.stage_name=('initial_arc' if degrees>60. else 'initial_continuous') if self.rotation_active else 'small_angle_translate'
        self.stage_history=[dict(step=0,stage=self.stage_name,yaw_error_deg=float(degrees))]
    def node(self,history):
        p,yaw=pose(self.env);error=abs(np.rad2deg(rotation.angle_error(yaw,self.env.target_yaw)))
        lifted=self.obs['robot0_eef_pos'][2]>=.895
        if self.rotation_active and error<=2.5 and lifted:
            self.rotation_active=False;self.stage_name='translation'
            self.stage_history.append(dict(step=len(self.actions),stage=self.stage_name,yaw_error_deg=float(error)))
        elif not self.rotation_active and error>=15.:
            self.rotation_active=True;self.stage_name='recovery_arc' if error>60. else 'recovery_continuous'
            self.stage_history.append(dict(step=len(self.actions),stage=self.stage_name,yaw_error_deg=float(error)))
        node=super().node(history);node['rotation_active']=self.rotation_active;node['hierarchical_stage']=self.stage_name
        return node

def choose(node,entries,goal,heading,branch):
    global ACTIVE
    ACTIVE=bool(node['rotation_active'])
    # When active, rotation.choose uses exactly the same contacts, response
    # rates, scoring and workspace bounds as before, without a distance gate.
    opts=rotation.choose(node,entries,goal,heading,branch)
    # A failed rotation selection must not silently execute translation while
    # the scheduler is still waiting for angle alignment.
    return [p for p in opts if p[1][0]>=12] if ACTIVE else opts

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',type=int,default=4);ap.add_argument('--seed',type=int,default=42000)
    ap.add_argument('--angles',type=float,nargs='+',default=[10,-10,35,-35]);ap.add_argument('--max-steps',type=int,default=2000)
    ap.add_argument('--video',action='store_true');ap.add_argument('--output',type=Path,default=ROOT/'results/hierarchical_pilot_01')
    ap.add_argument('--model',type=Path,default=ROOT/'calibration/rotation_round_02/response_model.json');a=ap.parse_args()
    if a.cases<1 or not 100<=a.max_steps<=10000 or not all(np.isfinite(a.angles)) or max(abs(x) for x in a.angles)>180:ap.error('Invalid arguments')
    model=json.loads(a.model.read_text())
    if not model.get('supplement_complete') or not all(x['ccw'] and x['cw'] for x in coverage(model['entries'])):raise RuntimeError('Incomplete calibration coverage')
    if a.output.exists():raise FileExistsError(a.output)
    for folder in ['diagnostics','demos','videos']:(a.output/folder).mkdir(parents=True)
    rotation.shared.LIMIT=a.max_steps;rotation.rotation_needed=needed
    forward.ForwardEpisode=HierarchicalEpisode;forward.candidates=choose
    digest=hashlib.sha256(a.model.read_bytes()).hexdigest();a.strategy='s_rotation_first_hierarchy'
    atomic_json(a.output/'run_config.json',dict(strategy=a.strategy,seed=a.seed,angles=a.angles,
        max_steps=a.max_steps,model_sha256=digest,enter_rotation_deg=15.,arc_threshold_deg=60.,exit_rotation_deg=2.5,
        unchanged='contacts, calibration, workspace bounds, low-level rotation/translation, success rules',
        large_angle_implementation='S existing material-following arc servo in repeated contacts; not the T-specific ArcRotation geometry',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    env=make_env(a.video);env.horizon=a.max_steps;env.expert_step_limit=a.max_steps;rows=[]
    try:
        for i in range(a.cases):
            seed=a.seed+i;angle=a.angles[i%len(a.angles)]
            try:row=forward.run_case(env,seed,angle,a,model,a.output,digest)
            except Exception as exc:row=dict(seed=seed,angle_deg=angle,success=False,error=repr(exc));print(row,flush=True)
            rows.append(row);fields=sorted(set().union(*(r.keys() for r in rows)))
            with (a.output/'summary.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    finally:env.close()
    print('FINISHED',sum(r['success'] for r in rows),'/',len(rows),flush=True)

if __name__=='__main__':main()
