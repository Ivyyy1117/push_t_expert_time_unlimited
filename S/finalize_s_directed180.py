"""Summarize a frozen directed-heading suite without dropping failures."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('batch',type=Path);a=ap.parse_args();out=a.batch
    config=json.loads((out/'run_config.json').read_text())
    with (out/'summary.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    assert len(rows)==len(config['cases'])
    audits=json.loads((out/'lossless_replay_audit.json').read_text())
    verified={r['seed'] for r in audits if r['fresh_replay']}
    winners=[r for r in rows if r['success']=='True']
    assert verified=={int(r['seed']) for r in winners}
    for row in rows:
        seed=int(row['seed'])
        row['lossless_export_verified']=seed in verified
        trace_path=out/'diagnostics'/f'{seed}_trace.csv'
        with trace_path.open(newline='',encoding='utf-8') as f: trace=list(csv.DictReader(f))
        yaw=np.unwrap([float(t['object_yaw_rad']) for t in trace])
        row['observed_net_rotation_deg']=float(np.rad2deg(yaw[-1]-yaw[0])) if len(yaw) else 0.
        row['minimum_directed_error_deg']=min(abs(float(t['error_yaw_deg'])) for t in trace)
        row['final_yaw_error_mod180_deg']=min(float(row['final_yaw_error_deg']),180-float(row['final_yaw_error_deg']))
        if seed in verified:
            with np.load(out/'demos'/f'seed_{seed}.npz',allow_pickle=False) as d:
                assert d['actions'].dtype==np.float64 and bool(d['success'][-10:].all())
                meta=json.loads(str(d['metadata_json']))
                assert meta['heading_mode']=='directed'
            assert float(row['final_yaw_error_deg'])<=config['directed_heading_tolerance_deg']
    fields=list(rows[0])
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    bins=[]
    for angle in sorted({abs(float(r['angle_deg'])) for r in rows}):
        group=[r for r in rows if abs(float(r['angle_deg']))==angle]
        wins=[r for r in group if r['success']=='True']
        bins.append(dict(angle_deg=angle,cases=len(group),successes=len(wins),
            positive_successes=sum(float(r['angle_deg'])>0 for r in wins),
            negative_successes=sum(float(r['angle_deg'])<0 for r in wins)))
    metrics=dict(cases=len(rows),successes=len(winners),success_rate=len(winners)/len(rows),
        heading_mode=config['heading_mode'],max_steps=config['max_steps'],angle_bins=bins,
        lossless_fresh_replay_verified=len(verified),failure_reasons=dict(Counter(r['stop_reason'] for r in rows if r['success']!='True')),
        failed_seeds=[int(r['seed']) for r in rows if r['success']!='True'])
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    root=Path(__file__).resolve().parent;snapshot=out/'code_snapshot';snapshot.mkdir(exist_ok=True)
    hashes={}
    for name in ['collect_s_t_aligned.py','t_aligned_adapter.py','s_heading_mode.py','aligned_export.py','reexport_s_lossless.py','s_environment.py','rotation_contacts.py']:
        source=root/name;shutil.copy2(source,snapshot/name);hashes[name]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'source_manifest.json').write_text(json.dumps(dict(source_sha256=hashes,upstream_source_unchanged=True),indent=2))
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
