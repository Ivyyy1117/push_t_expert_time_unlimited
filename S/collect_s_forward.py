"""Forward-only S controller with episode-local response updates and MP4 replay."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio
import collect_s as shared
from collect_s import Episode, candidates, overlap, cost
from s_environment import make_env, contacts
from calibrate_s import pose, rot, wrap, atomic_json
from geometry import tee_robot_contact
from rotation_controller import RepositioningPushTExpert

ROOT=Path(__file__).resolve().parent

class ForwardEpisode(Episode):
    def reached(self):return bool(super().reached())
    def valid(self):return bool(super().valid())
    def step(self,a,phase):
        result=super().step(a,phase)
        if result:self.rec.phases[-1]=('s_forward',phase)
        return result
    def push_live(self,cid,distance,rate,goal,heading):
        self.last_response=None
        p,yaw=pose(self.env);point,normal=contacts()[cid];n=rot(yaw)@normal
        point=p[:2]+rot(yaw)@point;app=point-.024*n
        if np.any(app<[-.26,-.25]) or np.any(app>[.21,.25]):return False
        wrist=RepositioningPushTExpert.wrist_rotation(SimpleNamespace(environment=self.env),n)
        if not self.move(np.r_[app,.91],45,'approach',wrist):return False
        if not self.move(np.r_[app,.824],30,'descend',wrist):return False
        anchor=None
        for _ in range(30):
            eef=np.asarray(self.obs['robot0_eef_pos']);a=self.command(np.r_[eef[:2],.824],wrist);a[:2]=n*.10
            if not self.step(a,'seek') or not self.valid():return False
            if self.ok():return self.finish()
            if tee_robot_contact(self.env)[1]:
                anchor=np.asarray(self.obs['robot0_eef_pos'])[:2].copy();before,heading0=pose(self.env)
                material=rot(-heading0)@(anchor-before[:2]);break
        if anchor is None:return False
        last_replan=0.;samples=[];target=distance
        for _ in range(90):
            if self.ok():break
            if not self.valid():return False
            eef=np.asarray(self.obs['robot0_eef_pos']);xy,angle=pose(self.env)
            travel=float((eef[:2]-anchor)@n);samples.append((travel,xy[:2].copy(),angle))
            # Fit remaining stroke from measured response, not imagined motion.
            if travel>=.004 and travel-last_replan>=.002:
                old=next((s for s in reversed(samples[:-1]) if travel-s[0]>=.003),None)
                if old is not None:
                    v=np.r_[(xy[:2]-old[1])/(travel-old[0]),wrap(angle-old[2])/(travel-old[0])]
                    if np.linalg.norm(v[:2])<2.8 and abs(v[2])<24:
                        upper=min(.025,max(0.,distance+.012-travel))
                        lengths=np.linspace(0,upper,16)
                        scores=[cost(xy[:2]+v[:2]*d,angle+v[2]*d,goal,heading)+.04*(1-overlap(xy[:2]+v[:2]*d,angle+v[2]*d,goal,heading)) for d in lengths]
                        target=float(np.clip(travel+lengths[int(np.argmin(scores))],max(travel,distance-.012),distance+.012))
                        last_replan=travel
            gap=target-travel
            if gap<=.0009 or abs(wrap(angle-heading0))>np.deg2rad(28):break
            cap=float(np.clip(gap*18,.045,.28));cmd=n*cap;desired=wrist
            if abs(wrap(angle-heading0))>np.deg2rad(4):
                live=rot(angle)@normal;t=np.array([-live[1],live[0]])
                error=xy[:2]+rot(angle)@material-eef[:2]
                if live@n<.80 or abs(error@t)>.018 or abs(error@live)>.025:break
                cmd=live*np.clip(cap+14*(error@live),.035,.35)+t*np.clip(24*(error@t),-.18,.18)
                rz=np.eye(3);rz[:2,:2]=rot(wrap(angle-heading0));desired=rz@wrist
            a=self.command(np.r_[eef[:2],.824],desired);a[:2]=cmd
            if not self.step(a,'push'):break
        after,angle=pose(self.env);travel=float((np.asarray(self.obs['robot0_eef_pos'])[:2]-anchor)@n)
        if travel>.004:
            measured=np.r_[rot(-heading0)@(after[:2]-before[:2]),wrap(angle-heading0)]/travel
            if np.linalg.norm(measured[:2])<2.8 and abs(measured[2])<24:
                self.last_response=measured
        if self.ok():return self.finish()
        eef=np.asarray(self.obs['robot0_eef_pos'])
        self.move(np.r_[eef[:2]-.016*n,eef[2]],18,'retreat')
        return self.move(np.r_[np.asarray(self.obs['robot0_eef_pos'])[:2],.91],30,'lift')

def render_movie(r,node,path):
    """Replay every executed action, encode T+1 frames, check final state."""
    temp=path.with_name(path.stem+'.partial.mp4');path.parent.mkdir(exist_ok=True)
    r.reset();count=0
    try:
        with imageio.get_writer(str(temp),fps=20,codec='libx264',pixelformat='yuv420p',macro_block_size=16) as writer:
            def frame(phase):
                nonlocal count
                raw=np.asarray(r.env.sim.render(width=640,height=480,camera_name='agentview'))[::-1].copy()
                im=Image.fromarray(raw);draw=ImageDraw.Draw(im)
                m=r.env.task_metrics();draw.rectangle((0,0,640,40),fill=(20,25,30))
                draw.text((8,5),f'S | seed={r.seed} angle={r.angle:+g} | step={len(r.actions)} | IoU={m["iou"]:.3f}',fill='white')
                draw.text((8,22),f'{phase} | stable={r.streak}/10 | success={r.reached()}',fill='white')
                writer.append_data(np.asarray(im));count+=1
            frame('reset')
            for a,tag in zip(node['actions'],node['tags']):r.step(a,tag);frame(tag)
        np.testing.assert_allclose(np.r_[r.env.sim.data.qpos,r.env.sim.data.qvel],node['state'],atol=2e-5,rtol=1e-5)
        if count!=len(node['actions'])+1:raise RuntimeError('Incomplete movie')
        temp.replace(path)
        reader=imageio.get_reader(str(path))
        try:
            if reader.count_frames()!=count:raise RuntimeError('Encoded frame count mismatch')
            reader.get_data(0);reader.get_data(count-1)
        finally:reader.close()
        return dict(video_path=str(path),video_frames=count,video_seconds=count/20)
    except Exception:
        temp.unlink(missing_ok=True);raise

def run_case(env,seed,angle,args,model,out,digest):
    entries=copy.deepcopy(model['entries']);r=ForwardEpisode(env,seed,angle)
    goal=env.sim.data.body_xpos[env.target_body_id,:2].copy();heading=env.target_yaw
    for _ in range(24):r.step(np.r_[np.zeros(6),1.],'close')
    best=r.node([]);best_value=cost(best['p'][0][:2],best['p'][1],goal,heading)
    history=[];memory=[];logs=[];stagnant=0;reason='step_cap'
    while len(r.actions)<args.max_steps-65 and r.valid():
        if r.ok():r.finish()
        if r.reached():reason='success';break
        if r.obs['robot0_eef_pos'][2]<.895:
            if not r.move(np.r_[np.asarray(r.obs['robot0_eef_pos'])[:2],.91],35,'prepare_lift'):
                reason='unsafe_handoff';break
        node=r.node(history);p,yaw=node['p'];bin_id=min(3,int(((yaw+np.pi)%(2*np.pi))/(np.pi/2)))
        opts=candidates(node,entries,goal,heading,18)
        ranked=[]
        for score,(cid,d) in opts:
            recent=[h for h in memory[-16:] if h['cid']==cid and np.linalg.norm(h['p']-p[:2])<.005 and abs(wrap(h['yaw']-yaw))<.08]
            if any(h['stalled'] for h in recent):continue
            visits=sum(np.linalg.norm(h['p']-p[:2])<.008 for h in memory[-12:])
            ranked.append((score+.007*len(recent)+.002*visits,cid,d))
        if not ranked:reason='no_new_contact';break
        _,cid,d=min(ranked);entry=next(e for e in entries if e['contact_id']==cid and e['yaw_bin']==bin_id)
        start_steps=len(r.actions);before=p[:2].copy();before_yaw=yaw
        clear=r.push_live(cid,d,np.array(entry['response_per_m_eef']),goal,heading)
        after,after_yaw=pose(env)
        if r.last_response is not None:
            old=np.array(entry['response_per_m_eef']);entry['response_per_m_eef']=(.5*old+.5*r.last_response).tolist()
        stalled=bool(np.linalg.norm(after[:2]-before)<.0015 and abs(wrap(after_yaw-before_yaw))<.026)
        memory.append(dict(cid=cid,p=before,yaw=before_yaw,stalled=stalled))
        history.append(dict(contact_id=cid,stroke_m=d,extrapolated=d>.025))
        current=r.node(history);m=current['metrics']
        if m['iou']>best['metrics']['iou']:best=current
        value=cost(after[:2],after_yaw,goal,heading)
        improved=value<best_value-.002 or m['iou']>max((x['iou'] for x in logs),default=0)+.015
        best_value=min(best_value,value);stagnant=0 if improved else stagnant+1
        logs.append(dict(contact_id=cid,stroke_m=d,steps=len(r.actions),elapsed=len(r.actions)-start_steps,
            iou=m['iou'],clear=bool(clear),stalled=stalled,
            yaw_error_deg=float(np.rad2deg(.5*wrap(2*(heading-after_yaw)))),
            position_error_mm=float(1000*np.linalg.norm(after[:2]-goal)),
            hierarchical_stage=getattr(r,'stage_name','unlayered'),
            mode='rotation' if any('rotate_servo'==tag for tag in r.tags[start_steps:]) else 'push',
            updated_response=r.last_response.tolist() if r.last_response is not None else None))
        atomic_json(out/'diagnostics'/f'seed_{seed}_progress.json',dict(seed=seed,angle=angle,corrections=logs))
        print(f'seed={seed} step={len(r.actions)} contact={cid} IoU={m["iou"]:.3f} stagnant={stagnant}',flush=True)
        if r.reached():reason='success';break
        if stagnant>=6:reason='no_progress_6_contacts';break
    if r.ok() and not r.reached():r.finish()
    success=bool(r.reached());final=r.node(history);demo=''
    stage_events=list(getattr(r,'stage_history',[]))
    if success:
        r.replay(final)
        if not r.reached() or not all(r.rec.success[-10:]):raise RuntimeError('Stable success replay failed')
        demo=r.rec.save(out/'demos'/f'seed_{seed}.npz',dict(shape='S',seed=seed,angle_deg=angle,
            strategy=getattr(args,'strategy','s_forward_local_feedback'),steps=len(r.actions),control_hz=20,action_dim=7,
            stable_steps=int(r.streak),replay_verified=True,model_sha256=digest,history=history,
            stage_transitions=stage_events))
    np.savez_compressed(out/'diagnostics'/f'seed_{seed}_trajectory.npz',actions=final['actions'],
        phases=np.array(final['tags']),metadata_json=np.array(json.dumps(dict(seed=seed,angle_deg=angle,success=success,stop_reason=reason))))
    row=dict(seed=seed,angle_deg=angle,success=success,steps=len(final['actions']),
        final_iou=final['metrics']['iou'],best_iou=max(best['metrics']['iou'],final['metrics']['iou']),
        final_yaw_error_deg=float(np.rad2deg(.5*wrap(2*(heading-final['p'][1])))),
        final_position_error_mm=float(1000*np.linalg.norm(final['p'][0][:2]-goal)),
        corrections=len(logs),stop_reason='success' if success else reason,demo_path=demo)
    if args.video:
        try:row.update(render_movie(r,final,out/'videos'/f'seed_{seed}_{"success" if success else "failure"}.mp4'))
        except Exception as exc:row['video_error']=repr(exc)
    atomic_json(out/'diagnostics'/f'seed_{seed}_report.json',dict(summary=row,corrections=logs,stage_transitions=stage_events))
    print(json.dumps(row),flush=True);return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42000);ap.add_argument('--max-steps',type=int,default=1000)
    ap.add_argument('--angles',type=float,nargs='+',default=[10,-10,35,-35]);ap.add_argument('--video',action='store_true')
    ap.add_argument('--model',type=Path,default=ROOT/'calibration/round_01/response_model.json')
    ap.add_argument('--output',type=Path,default=ROOT/'results/forward_pilot_01');a=ap.parse_args()
    if a.cases<1 or not 100<=a.max_steps<=10000 or not all(np.isfinite(a.angles)) or max(abs(x) for x in a.angles)>180:ap.error('Invalid arguments')
    model=json.loads(a.model.read_text());assert model['shape']=='S' and model['completed']==240
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    for name in ('diagnostics','demos','videos'):(a.output/name).mkdir(parents=True)
    digest=hashlib.sha256(a.model.read_bytes()).hexdigest();shared.LIMIT=a.max_steps
    atomic_json(a.output/'run_config.json',dict(strategy='forward_only',seed=a.seed,cases=a.cases,
        angles=a.angles,max_steps=a.max_steps,video=a.video,model_sha256=digest,
        controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        task='original S positions and 8 clutter objects; no physical branch resets for planning'))
    env=make_env(a.video);env.horizon=a.max_steps;env.expert_step_limit=a.max_steps;rows=[]
    try:
        for i in range(a.cases):
            seed=a.seed+i;angle=a.angles[i%len(a.angles)]
            try:row=run_case(env,seed,angle,a,model,a.output,digest)
            except Exception as exc:
                row=dict(seed=seed,angle_deg=angle,success=False,error=repr(exc));print(json.dumps(row),flush=True)
            rows.append(row);fields=sorted(set().union(*(r.keys() for r in rows)))
            with (a.output/'summary.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    finally:env.close()
    print(f'FINISHED validated demos: {sum(r["success"] for r in rows)}/{len(rows)}',flush=True)

if __name__=='__main__':main()
