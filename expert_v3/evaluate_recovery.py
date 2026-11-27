import csv,json,hashlib
from pathlib import Path
import sys

batch=Path(sys.argv[1]);root=Path(__file__).resolve().parent.parent
manifest=json.loads((batch/'manifest.json').read_text())
rows=list(csv.DictReader((batch/'summary.csv').open()))
assert len(rows)==manifest['jobs'] and not any(row.get('error') for row in rows)
reference=Path(manifest['reference_baseline'])
old={(r['shape'],r['seed']):r for r in csv.DictReader((reference/'summary.csv').open()) if r['arm']=='baseline'}
lines=['# 向目标平移恢复：实验结果','','| 形状 | 基线成功 | 当前成功 | 新成功seed | 新失败seed |','| --- | --- | --- | --- | --- |']
for shape in ('T','S'):
    group=[r for r in rows if r['shape']==shape]
    gained=[r['seed'] for r in group if r['success']=='True' and old[shape,r['seed']]['success']!='True']
    lost=[r['seed'] for r in group if r['success']!='True' and old[shape,r['seed']]['success']=='True']
    before=sum(old[shape,r['seed']]['success']=='True' for r in group);after=sum(r['success']=='True' for r in group)
    lines.append(f'| {shape} | {before}/{len(group)} | {after}/{len(group)} | {gained} | {lost} |')
requests=ready=0
for row in rows:
    p=batch/row['shape']/row['arm']/row['seed'];trace=list(csv.DictReader((p/'trace.csv').open()))
    events=json.loads((p/'recovery_events.json').read_text())
    for event in events:
        if event['event'] in ('requested','ready'):
            assert float(trace[event['step']-1]['eef_z'])>=.896,(p,event)
        requests+=event['event']=='requested';ready+=event['event']=='ready'
    if row['success']=='True':assert row['fresh_replay']=='True' and float(row['max_observation_error'])<=2e-5
for name,h in json.loads((batch/'source_hashes.json').read_text()).items():
    assert hashlib.sha256((root/'expert_v3'/name).read_bytes()).hexdigest()==h,name
for name,h in json.loads((batch/'dependency_hashes.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
lines+=['',f'恢复请求 {requests} 次，满足返回条件 {ready} 次；这些交接点均已抬升至至少0.896 m。',
        '所有成功轨迹通过独立新环境逐帧回放。核心代码与模型哈希核验通过。',
        '', '本修改保留正常向最终目标平移规划，恢复期间暂时禁止旋转优先请求。已执行平移接触、向目标靠近至少3 mm（或角度已达标）、留有工作区余量且下一段旋转预测可行后才能解除锁定。',
        '', '基线提交：466b685。结果不纳入Git提交。失败与新增退化保留在结果中，不按seed选择策略。']
(batch/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print('\n'.join(lines))
