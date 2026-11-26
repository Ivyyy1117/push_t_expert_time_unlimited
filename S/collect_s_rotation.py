"""S forward control with measured bidirectional contacts and angle servo."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import collect_s as shared
import collect_s_forward as forward
from collect_s_forward import ForwardEpisode
from rotation_contacts import all_contacts,coverage
from s_environment import make_env
from calibrate_s import pose,rot,wrap,atomic_json
from geometry import tee_robot_contact
from rotation_controller import RepositioningPushTExpert

ROOT=Path(__file__).resolve().parent
BASE_CANDIDATES=forward.candidates
shared.contacts=all_contacts
forward.contacts=all_contacts

def angle_error(yaw,heading):return .5*wrap(2*(heading-yaw))
def rotation_needed(p,yaw,goal,heading):
    return np.linalg.norm(p[:2]-goal)<.055 and abs(angle_error(yaw,heading))>np.deg2rad(3.)

def choose(node,entries,goal,heading,branch):
    p,yaw=node['p'];err=angle_error(yaw,heading)
    if rotation_needed(p,yaw,goal,heading):
        b=min(3,int(((yaw+np.pi)%(2*np.pi))/(np.pi/2)));opts=[]
        for e in entries:
            if e['yaw_bin']!=b or not e.get('reliable'):continue
            cid=e['contact_id'];v=np.array(e['response_per_m_eef'])
            # Use the new measured outer-edge levers, not weak translation contacts.
            if cid<12 or v[2]*err<=0 or abs(v[2])<3.:continue
            cp,n=all_contacts()[cid];app=p[:2]+rot(yaw)@(cp-.024*n)
            if np.any(app<[-.26,-.25]) or np.any(app>[.21,.25]):continue
            distance=float(np.clip(abs(err/v[2]),.004,.065))
            predicted=p[:2]+rot(yaw)@v[:2]*distance
            end_tool=predicted+rot(yaw+v[2]*distance)@(cp-.012*n)
            remaining=abs(err-v[2]*distance)
            # Dedicated rotation accepts temporary translation; penalize drift and reach.
            reach_penalty=6*(max(0.,app[0]-.16)+max(0.,end_tool[0]-.18))
            score=remaining+.35*np.linalg.norm(predicted-goal)+.08*np.linalg.norm(node['eef'][:2]-app)+reach_penalty
            opts.append((score,(cid,distance)))
        if opts:return sorted(opts)[:branch]
    if np.linalg.norm(p[:2]-goal)<.07 and abs(err)<=np.deg2rad(3.):
        # Once aligned, select a physically improving local trim; do not sacrifice
        # current alignment for an optimistic multi-contact distant endpoint.
        b=min(3,int(((yaw+np.pi)%(2*np.pi))/(np.pi/2)));opts=[]
        for e in entries:
            if e['yaw_bin']!=b or not e.get('reliable') or e['contact_id']>=12:continue
            cid=e['contact_id'];v=np.asarray(e['response_per_m_eef']);world=rot(yaw)@v[:2]
            cp,n=all_contacts()[cid];app=p[:2]+rot(yaw)@(cp-.024*n)
            if np.any(app<[-.26,-.25]) or np.any(app>[.18,.25]):continue
            q=np.r_[p[:2]-goal,-.045*err];response=np.r_[world,.045*v[2]]
            ideal=float(-q@response/max(response@response,1e-8))
            for d in sorted(set(float(np.clip(d,.002,.045)) for d in [.002,.004,.008,.015,.025,.04,ideal])):
                end=p[:2]+world*d;ang=wrap(yaw+v[2]*d)
                score=shared.cost(end,ang,goal,heading)+.05*(1-shared.overlap(end,ang,goal,heading))+.0008*np.linalg.norm(node['eef'][:2]-app)
                opts.append((score,(cid,d)))
        if opts:return sorted(opts)[:branch]
    # Preserve the original translation policy; added eccentric contacts serve angle control.
    return BASE_CANDIDATES(node,[e for e in entries if e['contact_id']<12],goal,heading,branch)

class RotationEpisode(ForwardEpisode):
    def push_live(self,cid,distance,rate,goal,heading):
        p,yaw=pose(self.env)
        if rotation_needed(p,yaw,goal,heading) and rate[2]*angle_error(yaw,heading)>0 and abs(rate[2])>1:
            return self.rotate(cid,distance,rate,heading)
        return super().push_live(cid,distance,rate,goal,heading)

    def rotate(self,cid,distance,rate,heading):
        self.last_response=None
        p,yaw=pose(self.env);cp,normal=all_contacts()[cid];n=rot(yaw)@normal
        app=p[:2]+rot(yaw)@(cp-.024*normal)
        wrist=RepositioningPushTExpert.wrist_rotation(SimpleNamespace(environment=self.env),n)
        if not self.move(np.r_[app,.91],45,'rotate_approach',wrist):return False
        if not self.move(np.r_[app,.824],30,'rotate_descend',wrist):return False
        for _ in range(30):
            eef=np.asarray(self.obs['robot0_eef_pos']);a=self.command(np.r_[eef[:2],.824],wrist);a[:2]=n*.08
            if not self.step(a,'rotate_seek') or not self.valid():return False
            if tee_robot_contact(self.env)[1]:break
        else:return False
        start,initial_yaw=pose(self.env);initial_err=angle_error(initial_yaw,heading)
        eef0=np.asarray(self.obs['robot0_eef_pos'])[:2].copy()
        anchor=rot(-initial_yaw)@(eef0-start[:2]);last_err=abs(initial_err);stalled=0
        for _ in range(140):
            if self.ok():break
            if not self.valid():return False
            xy,ang=pose(self.env);err=angle_error(ang,heading)
            if abs(err)<=np.deg2rad(2.) or err*initial_err<=0:break
            if abs(err)>abs(initial_err)+np.deg2rad(3.):break
            stalled=stalled+1 if abs(err)>last_err-np.deg2rad(.04) else 0;last_err=abs(err)
            if stalled>=18:break
            live=rot(ang)@normal;t=np.array([-live[1],live[0]])
            eef=np.asarray(self.obs['robot0_eef_pos']);drift=xy[:2]+rot(ang)@anchor-eef[:2]
            if abs(drift@t)>.020 or abs(drift@live)>.028:break
            cap=float(np.clip(abs(err/rate[2])*15,.045,.23))
            cmd=live*np.clip(cap+14*(drift@live),.03,.30)+t*np.clip(24*(drift@t),-.20,.20)
            rz=np.eye(3);rz[:2,:2]=rot(wrap(ang-initial_yaw));desired=rz@wrist
            action=self.command(np.r_[eef[:2],.824],desired);action[:2]=cmd
            if not self.step(action,'rotate_servo'):break
            if np.linalg.norm(eef[:2]-eef0)>.13:break
        end,ang=pose(self.env);travel=float((np.asarray(self.obs['robot0_eef_pos'])[:2]-eef0)@n)
        if travel>.004:
            measured=np.r_[rot(-initial_yaw)@(end[:2]-start[:2]),wrap(ang-initial_yaw)]/travel
            if np.linalg.norm(measured[:2])<2.8 and abs(measured[2])<24:self.last_response=measured
        if self.ok():return self.finish()
        eef=np.asarray(self.obs['robot0_eef_pos']);live=rot(ang)@normal
        self.move(np.r_[eef[:2]-.016*live,eef[2]],18,'rotate_retreat')
        return self.move(np.r_[np.asarray(self.obs['robot0_eef_pos'])[:2],.91],30,'rotate_lift')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',type=int,default=4);ap.add_argument('--seed',type=int,default=42000)
    ap.add_argument('--angles',type=float,nargs='+',default=[10,-10,35,-35]);ap.add_argument('--max-steps',type=int,default=1000)
    ap.add_argument('--video',action='store_true');ap.add_argument('--output',type=Path,default=ROOT/'results/rotation_pilot_02')
    ap.add_argument('--model',type=Path,default=ROOT/'calibration/rotation_round_02/response_model.json');a=ap.parse_args()
    model=json.loads(a.model.read_text())
    if not model.get('supplement_complete') or not all(x['ccw'] and x['cw'] for x in coverage(model['entries'])):
        raise RuntimeError('Incomplete measured bidirectional coverage')
    if a.output.exists():raise FileExistsError(a.output)
    for folder in ['diagnostics','demos','videos']:(a.output/folder).mkdir(parents=True)
    shared.LIMIT=a.max_steps;forward.ForwardEpisode=RotationEpisode;forward.candidates=choose
    digest=hashlib.sha256(a.model.read_bytes()).hexdigest();a.strategy='s_outer_edge_rotation'
    atomic_json(a.output/'run_config.json',dict(strategy='s_outer_edge_rotation',seed=a.seed,angles=a.angles,
        max_steps=a.max_steps,model_sha256=digest,coverage=coverage(model['entries']),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),initial_scene_unchanged=True))
    env=make_env(a.video);env.horizon=a.max_steps;env.expert_step_limit=a.max_steps;rows=[]
    try:
        for i in range(a.cases):
            seed=a.seed+i;angle=a.angles[i%len(a.angles)]
            try:row=forward.run_case(env,seed,angle,a,model,a.output,digest)
            except Exception as exc:row=dict(seed=seed,angle_deg=angle,success=False,error=repr(exc));print(row,flush=True)
            rows.append(row)
            fields=sorted(set().union(*(r.keys() for r in rows)))
            with (a.output/'summary.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    finally:env.close()
    print('FINISHED',sum(r['success'] for r in rows),'/',len(rows),flush=True)

if __name__=='__main__':main()
