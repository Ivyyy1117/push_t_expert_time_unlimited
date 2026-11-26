"""Finalize audit-aware summaries and reproducibility snapshots."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
FILES=['t_aligned_adapter.py','collect_s_t_aligned.py','aligned_export.py','reexport_s_lossless.py','s_environment.py','rotation_contacts.py']

def main():
    for name in ['t_aligned_regression_03','t_aligned_wide24_01']:
        batch=ROOT/'results'/name
        with (batch/'summary.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
        audits=json.loads((batch/'lossless_replay_audit.json').read_text());lookup={r['seed']:r for r in audits}
        wins=[r for r in rows if r['success']=='True'];assert len(wins)==len(audits)
        assert all(r['fresh_replay'] and r['max_all_observation_error']<=2e-5 for r in audits)
        for r in rows:
            angle=float(r['final_yaw_error_deg']);r['final_yaw_error_mod180_deg']=min(angle,180-angle)
            r['lossless_export_verified']=bool(int(r['seed']) in lookup)
        for path in (batch/'demos').glob('*.npz'):
            with np.load(path,allow_pickle=False) as d:
                m=json.loads(str(d['metadata_json']));n=len(d['actions'])
                assert d['actions'].dtype==np.float64 and m['export_precision']=='float64_as_executed'
                assert d['actions'].shape==(n,7) and np.isfinite(d['actions']).all() and np.max(abs(d['actions']))<=1
                assert len(d['iou'])==n+1 and all(d['success'][-10:])
        assert len(list((batch/'demos').glob('*.npz')))==len(wins)
        with (batch/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        metrics=dict(cases=len(rows),successes=len(wins),success_rate=len(wins)/len(rows),
            baseline_successes=sum(r['method']=='baseline' for r in wins),
            forward_successes=sum(r['method']=='forward_loop' for r in wins),
            mean_success_steps=float(np.mean([int(r['steps']) for r in wins])),
            lossless_fresh_replay_verified=len(audits),
            failed_seeds=[int(r['seed']) for r in rows if r['success']!='True'])
        (batch/'metrics.json').write_text(json.dumps(metrics,indent=2))
        snapshot=batch/'code_snapshot';snapshot.mkdir(exist_ok=True)
        hashes={}
        for item in FILES:
            source=ROOT/item;shutil.copy2(source,snapshot/item);hashes['S/'+item]=hashlib.sha256(source.read_bytes()).hexdigest()
        source_dir=ROOT.parent/'src'
        for path in sorted(source_dir.glob('*.py')):hashes['src/'+path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        (batch/'source_manifest.json').write_text(json.dumps(dict(upstream_commit='eef32bbc08365b5279c21e6d55316f8e7686b082',
            hashes=hashes,policy_frozen_before_wide24=True,export='lossless float64, independently replayed'),indent=2))
        print(name,json.dumps(metrics),flush=True)

if __name__=='__main__':main()
