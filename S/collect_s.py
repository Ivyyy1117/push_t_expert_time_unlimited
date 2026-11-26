"""Model-guided physical search and replay-validated state demos for S."""
import argparse
import csv
import hashlib
import heapq
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon
from s_environment import make_env, contacts, OUTLINE
from calibrate_s import pose, rot, wrap, atomic_json
from dataset import exact_yaw_reset, reseed, DemoRecorder
from geometry import tee_robot_contact
from rotation_controller import RepositioningPushTExpert

ROOT=Path(__file__).resolve().parent
LIMIT=400

class Episode:
    def __init__(self,env,seed,angle):
        self.env=env;self.seed=seed;self.angle=angle;self.physical_steps=0
        self.reset()
    def reset(self):
        self.obs=exact_yaw_reset(self.env,self.seed,self.angle,reseed)
        self.actions=[];self.tags=[];self.streak=0;self.rec=DemoRecorder()
        self.rec.observe(self.obs,self.env,self.env.task_metrics(),self.ok())
    def ok(self):return bool(self.env._check_success())
    def valid(self):
        m=self.env.task_metrics();return m['upright'] and m['on_table']
    def reached(self):return self.streak>=10 and self.obs['robot0_eef_pos'][2]>=.895
    def step(self,a,phase):
        if len(self.actions)>=LIMIT:return False
        a=np.asarray(a,dtype=np.float32)
        if a.shape!=(7,) or not np.isfinite(a).all() or np.max(abs(a))>1.00001:raise ValueError('Bad action')
        self.rec.action(a,'s_model_search',phase)
        self.obs,_,_,_=self.env.step(a.copy());self.physical_steps+=1
        self.actions.append(a.copy());self.tags.append(phase)
        self.streak=self.streak+1 if self.ok() else 0
        self.rec.observe(self.obs,self.env,self.env.task_metrics(),self.ok())
        return True
    def command(self,target,wrist=None,cap=.65):
        omega=np.zeros(3)
        if wrist is not None:
            cur=self.env.sim.data.site_xmat[self.env.robots[0].eef_site_id['right']].reshape(3,3)
            omega=np.clip(Rotation.from_matrix(wrist@cur.T).as_rotvec()/.5,-.5,.5)
        return np.r_[np.clip((target-self.obs['robot0_eef_pos'])*18,-cap,cap),omega,1.]
    def move(self,target,budget,phase,wrist=None):
        for _ in range(budget):
            if not self.valid() or not self.step(self.command(target,wrist),phase):return False
            if np.linalg.norm(self.obs['robot0_eef_pos']-target)<.006:return True
        return False
    def finish(self):
        for _ in range(40):
            if not self.ok():return False
            if self.reached():return True
            eef=np.asarray(self.obs['robot0_eef_pos'])
            if not self.step(self.command(np.r_[eef[:2],.95]),'success_lift'):break
        return self.reached()
    def replay(self,node):
        self.reset()
        for a,tag in zip(node['actions'],node['tags']):self.step(a,tag)
        state=np.r_[self.env.sim.data.qpos,self.env.sim.data.qvel]
        np.testing.assert_allclose(state,node['state'],atol=2e-5,rtol=1e-5)
    def node(self,history):
        return dict(actions=self.actions.copy(),tags=self.tags.copy(),history=list(history),
            state=np.r_[self.env.sim.data.qpos,self.env.sim.data.qvel].copy(),
            metrics=self.env.task_metrics(),p=pose(self.env),eef=np.asarray(self.obs['robot0_eef_pos']).copy())
    def push(self,cid,distance):
        p,yaw=pose(self.env);point,normal=contacts()[cid];n=rot(yaw)@normal
        point=p[:2]+rot(yaw)@point;approach=point-.024*n
        if np.any(approach<[-.26,-.25]) or np.any(approach>[.21,.25]):return False
        wrist=RepositioningPushTExpert.wrist_rotation(SimpleNamespace(environment=self.env),n)
        if not self.move(np.r_[approach,.91],45,'approach',wrist):return False
        if not self.move(np.r_[approach,.824],30,'descend',wrist):return False
        anchor=None
        for _ in range(30):
            eef=np.asarray(self.obs['robot0_eef_pos']);a=self.command(np.r_[eef[:2],.824],wrist);a[:2]=n*.10
            if not self.step(a,'seek') or not self.valid():return False
            if self.ok():return self.finish()
            if tee_robot_contact(self.env)[1]:anchor=np.asarray(self.obs['robot0_eef_pos'])[:2].copy();break
        if anchor is None:return False
        for _ in range(85):
            if self.ok():return self.finish()
            eef=np.asarray(self.obs['robot0_eef_pos']);travel=float((eef[:2]-anchor)@n)
            if travel>=distance-.001:break
            if not self.valid():return False
            a=self.command(np.r_[eef[:2],.824],wrist)
            a[:2]=n*np.clip((distance-travel)*18,.045,.28)
            if not self.step(a,'push'):return False
        eef=np.asarray(self.obs['robot0_eef_pos'])
        if not self.move(np.r_[eef[:2]-.016*n,eef[2]],16,'retreat',wrist):return False
        return self.move(np.r_[np.asarray(self.obs['robot0_eef_pos'])[:2],.91],28,'lift')

def overlap(p,yaw,goal,heading):
    a=Polygon(OUTLINE@rot(yaw).T+p);b=Polygon(OUTLINE@rot(heading).T+goal)
    return a.intersection(b).area/a.union(b).area

def cost(p,yaw,goal,heading):
    # Orientation is modulo pi for the symmetric S footprint.
    angle=.5*wrap(2*(yaw-heading))
    return np.linalg.norm(p-goal)+.045*abs(angle)

def candidates(node,entries,goal,heading,branch):
    p,yaw=node['p'];p=p[:2];eef=node['eef'][:2]
    # Predict up to three contacts, execute only the first, then observe/replan.
    beam=[(0.,p,yaw,0,None)];options={}
    for depth in range(3):
        nxt=[]
        for _,xy,angle,steps,first in beam:
            bin_id=min(3,int(((angle+np.pi)%(2*np.pi))/(np.pi/2)))
            for e in entries:
                if e['yaw_bin']!=bin_id or not e['reliable']:continue
                cid=e['contact_id'];v=np.asarray(e['response_per_m_eef']);world=rot(angle)@v[:2]
                cp,normal=contacts()[cid];app=xy+rot(angle)@(cp-.024*normal)
                if np.any(app<[-.26,-.25]) or np.any(app>[.21,.25]):continue
                ideal=float((goal-xy)@world/max(world@world,1e-8))
                distances=sorted(set(round(float(np.clip(d,.004,.065)),4) for d in [.008,.018,.025,.045,.065,ideal]))
                for d in distances:
                    # Longer than 25mm is an explicit extrapolation, not new calibration.
                    end=xy+world*d;turn=wrap(angle+v[2]*d)
                    if np.any(end<[-.23,-.23]) or np.any(end>[.19,.23]):continue
                    dt=int(55+d/.0025+(np.linalg.norm(app-eef)/.005 if depth==0 else 12))
                    total=steps+dt
                    if len(node['actions'])+total>LIMIT-12:continue
                    first_action=first or (cid,d)
                    score=cost(end,turn,goal,heading)+.035*(1-overlap(end,turn,goal,heading))+.00006*total
                    nxt.append((score,end,turn,total,first_action))
                    options[first_action]=min(score,options.get(first_action,float('inf')))
        nxt.sort(key=lambda x:x[0]);beam=nxt[:18]
        if not beam:break
    ranked=sorted(options,key=options.get);selected=[]
    for key in ranked:
        if key[0] not in [k[0] for k in selected]:selected.append(key)
        if len(selected)>=min(3,branch):break
    for key in ranked:
        if len(selected)>=branch:break
        if key not in selected:selected.append(key)
    return [(options[k],k) for k in selected]

def run_case(env,seed,angle,args,entries,out,model_hash):
    r=Episode(env,seed,angle);initial=r.node([])
    goal=env.sim.data.body_xpos[env.target_body_id,:2].copy();heading=env.target_yaw
    for _ in range(24):r.step(np.r_[np.zeros(6),1.],'close')
    root=r.node([]);best=root;win=None;queue=[];serial=itertools.count();logs=[]
    def enqueue(node):
        for score,(cid,d) in candidates(node,entries,goal,heading,args.branch):
            heapq.heappush(queue,(score,next(serial),node,cid,d))
    enqueue(root)
    for trial in range(args.trials):
        if not queue:break
        _,_,parent,cid,d=heapq.heappop(queue)
        r.replay(parent);good=r.push(cid,d)
        if r.ok() and not r.reached():r.finish()
        child=r.node(parent['history']+[dict(contact_id=cid,stroke_m=d,extrapolated=d>.025)])
        logs.append(dict(trial=trial+1,contact_id=cid,stroke_m=d,steps=len(r.actions),
            iou=child['metrics']['iou'],clear=bool(good),stable_success=r.reached()))
        if child['metrics']['iou']>best['metrics']['iou']:best=child
        if r.reached():win=child;break
        if good and r.valid() and len(r.actions)<LIMIT-65:
            dp=np.linalg.norm(child['p'][0]-parent['p'][0]);dy=abs(wrap(child['p'][1]-parent['p'][1]))
            if dp>.002 or dy>.03:enqueue(child)
    saved=''
    if win is not None:
        r.replay(win)
        if not r.reached() or not all(r.rec.success[-10:]):raise RuntimeError('Success replay failed')
        saved=r.rec.save(out/'demos'/f'seed_{seed}.npz',dict(shape='S',seed=seed,angle_deg=angle,
            strategy='s_calibrated_physical_search',control_hz=20,action_dim=7,
            stable_steps=r.streak,steps=len(r.actions),model_sha256=model_hash,
            history=win['history'],replay_verified=True,split='pilot_train_candidate'))
    np.savez_compressed(out/'diagnostics'/f'seed_{seed}_best.npz',actions=best['actions'],
        metadata_json=np.array(json.dumps(dict(success=bool(win),metrics=best['metrics'],history=best['history']))))
    row=dict(seed=seed,angle_deg=angle,success=bool(win),trials=len(logs),
        best_iou=best['metrics']['iou'],steps=len(win['actions']) if win else '',demo_path=saved,
        physical_steps_including_replays=r.physical_steps)
    atomic_json(out/'diagnostics'/f'seed_{seed}.json',dict(summary=row,trials=logs))
    print(json.dumps(row),flush=True)
    return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',type=int,default=4)
    ap.add_argument('--trials',type=int,default=24);ap.add_argument('--branch',type=int,default=5)
    ap.add_argument('--seed',type=int,default=42000)
    ap.add_argument('--model',type=Path,default=ROOT/'calibration/round_01/response_model.json')
    ap.add_argument('--output',type=Path,default=ROOT/'results/generation_pilot_01')
    a=ap.parse_args()
    if min(a.cases,a.trials,a.branch)<1:ap.error('Budgets must be positive')
    model=json.loads(a.model.read_text());assert model['shape']=='S' and model['completed']==model['planned']
    digest=hashlib.sha256(a.model.read_bytes()).hexdigest()
    if a.output.exists():raise RuntimeError('Choose a new --output directory; results are never overwritten')
    a.output.mkdir(parents=True)
    for folder in ('demos','diagnostics'):(a.output/folder).mkdir()
    atomic_json(a.output/'run_config.json',dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        model_sha256=digest,collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        success_iou=.85,stable_steps=10,horizon=LIMIT,angles=[10,-10,35,-35],
        note='Pilot; original task positions, 8 clutter objects. Linear extrapolation up to65mm; physical search verifies results.'))
    env=make_env(False);rows=[]
    try:
        for i in range(a.cases):
            seed=a.seed+i;angle=[10,-10,35,-35][i%4]
            try:row=run_case(env,seed,angle,a,model['entries'],a.output,digest)
            except Exception as exc:
                row=dict(seed=seed,angle_deg=angle,success=False,error=repr(exc));print(json.dumps(row),flush=True)
            rows.append(row)
            keys=sorted(set().union(*(x.keys() for x in rows)))
            with (a.output/'summary.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    finally:env.close()
    print(f"Completed: {sum(x['success'] for x in rows)}/{len(rows)} validated demos",flush=True)

if __name__=='__main__':main()
