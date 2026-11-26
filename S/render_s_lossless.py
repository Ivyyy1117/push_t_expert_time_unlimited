"""Render a saved successful trajectory with its original heading mode."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from t_aligned_adapter import install
from s_environment import make_env


def main():
    ap=argparse.ArgumentParser();ap.add_argument('batch',type=Path);ap.add_argument('seed',type=int);a=ap.parse_args()
    install(json.loads((a.batch/'adapted_model/contact_response_model.json').read_text()))
    from aligned_export import record_actions
    from dataset import Video
    with np.load(a.batch/'demos'/f'seed_{a.seed}.npz',allow_pickle=False) as d:
        meta=json.loads(str(d['metadata_json']));actions=d['actions'].copy();tags=list(zip(d['stage'],d['phase']))
    config=json.loads((a.batch/'run_config.json').read_text());env=make_env(True);env.horizon=config['max_steps']
    try:
        _,node,r=record_actions(env,a.seed,meta['initial_yaw_deg'],actions,tags,config['max_steps'],
            dtype=np.float64,heading_mode=meta.get('heading_mode','equivalent'))
        r.recording=None
        path=a.batch/'videos'/f'seed_{a.seed}_success.mp4'
        video=Video(path,env,SimpleNamespace(camera='agentview',width=640,height=480))
        try:r.replay_video(node,lambda t,m,tag,ok:video.append(f'S seed {a.seed}',t,m,*tag,ok))
        finally:video.close()
        import imageio.v2 as imageio
        reader=imageio.get_reader(path)
        try:
            frames=reader.count_frames();assert frames==len(actions)+1
            reader.get_data(0);reader.get_data(frames-1)
        finally:reader.close()
        print(json.dumps(dict(video=str(path),frames=frames,final_iou=node.metrics['iou'],
            final_yaw_error_deg=node.metrics['yaw_error_degrees'])),flush=True)
    finally:env.close()


if __name__=='__main__':main()
