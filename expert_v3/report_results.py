"""Validate the entire paired matrix and write a reproducible comparison."""
import argparse,csv,hashlib,json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('batch',type=Path);a=ap.parse_args();batch=a.batch
    manifest=json.loads((batch/'manifest.json').read_text())
    rows=list(csv.DictReader((batch/'summary.csv').open()))
    assert len(rows)==manifest['jobs'],(len(rows),manifest['jobs'])
    if manifest.get('reference_baseline'):
        reference=Path(manifest['reference_baseline'])
        assert json.loads((reference/'dependency_hashes.json').read_text())==json.loads((batch/'dependency_hashes.json').read_text())
        previous=list(csv.DictReader((reference/'summary.csv').open()))
        rows += [row for row in previous if row['arm']=='baseline']
    assert not any(r.get('error') for r in rows)
    by={(r['shape'],r['arm'],int(r['seed'])):r for r in rows}
    assert len(by)==len(rows)
    pairs=[];lines=['# v3 配对回归结果','', '| 物体 | 原版成功 | v3成功 | 动作/观测完全一致 |','| --- | --- | --- | --- |']
    for shape in manifest['shapes']:
        counts={arm:0 for arm in ('baseline','v3')};equal=0
        for seed,angle in manifest['cases']:
            old=by[shape,'baseline',seed];new=by[shape,'v3',seed]
            same=all(old[key]==new[key] for key in ('action_sha256','observation_sha256','success','steps','reason'))
            equal+=same
            for arm,row in [('baseline',old),('v3',new)]:
                counts[arm]+=row['success']=='True'
                if row['success']=='True':assert row['fresh_replay']=='True' and float(row['max_observation_error'])<=2e-5
            pairs.append(dict(shape=shape,seed=seed,angle=angle,identical=same,baseline_success=old['success'],v3_success=new['success'],baseline_reason=old['reason'],v3_reason=new['reason']))
        n=len(manifest['cases']);lines.append(f"| {shape} | {counts['baseline']}/{n} | {counts['v3']}/{n} | {equal}/{n} |")
    root=Path(__file__).resolve().parent.parent
    dependencies=json.loads((batch/'dependency_hashes.json').read_text())
    changed=[p for p,h in dependencies.items() if hashlib.sha256((root/p).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    code=json.loads((batch/'source_hashes.json').read_text())
    changed=[p for p,h in code.items() if hashlib.sha256((root/'expert_v3'/p).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    failures=[p for p in pairs if not p['identical']]
    lines+=['',f"场景配对 {len(pairs)} 组；差异 {len(failures)} 组。动作使用float64原始值比较，观测逐帧哈希比较。",
        '','成功轨迹全部在新建环境中重新回放并比较逐帧观测。运行所用核心源文件与模型哈希未发生变化。',
        '', '测试覆盖原4个seed和24个正负大角度场景；T/S分别执行。每场2000步。S使用有向角度标准（额外要求角度误差≤5°），不接受180°等价。',
        '', '本结果只支持本组场景的兼容性结论，未声称所有新场景都会成功。12°交接目标未启用。']
    if failures:lines+=['','差异：',json.dumps(failures,ensure_ascii=False,indent=2)]
    if manifest.get('reference_baseline'):
        lines+=['',f"最终v3重新运行56场；原版使用刚完成的冻结对照：`{manifest['reference_baseline']}`。已核对底层代码和模型哈希完全一致。"]
    historical=root/'expert_v2'/'results'/'paired_28_01'/'summary.csv'
    if historical.exists():
        old_rows=list(csv.DictReader(historical.open()))
        lines+=['','## 与v2的12°交接版本对照（历史记录，非本次重跑）','',
                '| 物体 | v2历史成功 | v3本次成功 | 原v2成功、v3失败 | 原v2失败、v3成功 |',
                '| --- | --- | --- | --- | --- |']
        for shape in manifest['shapes']:
            old={int(row['seed']):row for row in old_rows if row['shape']==shape and row['arm']=='unified12_staged'}
            assert set(old)=={seed for seed,_ in manifest['cases']}
            lost=[seed for seed in old if old[seed]['success']=='True' and by[shape,'v3',seed]['success']!='True']
            gained=[seed for seed in old if old[seed]['success']!='True' and by[shape,'v3',seed]['success']=='True']
            n=len(old);previous=sum(row['success']=='True' for row in old.values())
            current=sum(by[shape,'v3',seed]['success']=='True' for seed in old)
            lines.append(f'| {shape} | {previous}/{n} | {current}/{n} | {lost} | {gained} |')
        lines+=['','v3本次选择原版策略作为兼容基线，未启用v2的12°交接及统一小角度路线。与原版动作一致，不代表同时保留v2所有场景的增益。']
    (batch/'comparison.json').write_text(json.dumps(pairs,indent=2),encoding='utf8')
    (batch/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))

if __name__=='__main__':main()
