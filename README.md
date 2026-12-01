# 用 Panda 机械臂推 T、S、A、R

机械臂在 MuJoCo 桌面上把字母推到绿色目标轮廓，并对齐朝向。四种字母共用同一套动作专家，各自提供几何形状、候选接触点和标定得到的推动响应。专家读取仿真位姿，执行真实接触，并记录可回放的动作示范。使用这些示范训练视觉策略的步骤见 [ACT 指南](act/README.md)。

## 动作专家怎样完成一次推动

顶层决定何时交给旋转或平移。一次旋转或平移可以包含多次接触；每推一次，当前控制器都能根据实际运动调整下一步。图中的 **15° 是开局分流阈值**，独立旋转以约 **2.5°** 为目标。进入平移后，控制器仍可纠正小角度偏差。

```mermaid
flowchart TD
    subgraph Task["任务调度层"]
        Start["读取物体位姿、目标和字母标定"] --> Gate{"初始角度误差 ≥ 15°？"}
    end
    subgraph Control["旋转与平移控制层"]
        Rot["独立旋转会话<br/>预测当前推动和下一次换点"]
        Move["分阶段平移<br/>边推边修正小角度偏差"]
        Plan["平移重新选点<br/>四接触前瞻或末端短推"]
        Recover["位置恢复<br/>先往目标平移，再检查能否继续旋转"]
    end
    Gate -->|"是"| Rot
    Gate -->|"否"| Move
    Rot -->|"开局旋转完成，安全交接"| Move
    Move -->|"原计划耗尽或停滞，安全交接"| Plan
    Rot -->|"旋转期间位置越界"| Recover
    Recover -->|"回到工作区，仍需旋转"| Rot
    Recover -->|"回到工作区且角度已对齐"| Plan
    Rot -->|"开局旋转受阻或后续旋转结束"| Plan
    Plan -->|"需要独立修角"| Rot
    Plan -->|"执行第一推，实测后重选"| Plan
```

**两种前瞻解决不同的问题。** 旋转选点时，专家估算这一推能转多少、会把物体带到哪里，以及下一次能否换到合适的接触点。开局误差约 15–60° 时使用 Continuous，超过约 60° 时使用 Arc，两者共用选点和接触执行逻辑。平移的四接触前瞻则预测最多四次接触组成的路线，每次只执行第一推。位置误差小于 5 毫米且角度误差小于 5° 时，平移选点还会比较 1–6 毫米的短推，选择预计能提高轮廓重合度的一步。

**每条路线都受同一套结束条件约束。** 达标后退离、抬升并验证稳定成功；姿态失效、预算耗尽，或前瞻阶段找不到可用接触时，记录失败原因。前瞻阶段连续六次接触未取得足够进展也会停止。

### 从流程找到代码

| 层级 | 负责什么 | 对应脚本 |
|---|---|---|
| 顶层调度 | 开局分流、旋转与平移的交接、任务结束 | [task_manager.py](expert_v3/task_manager.py) · [state.py](expert_v3/state.py) |
| 旋转控制 | 管理一次旋转会话的多次尝试，预测并选择接触点，执行接近、推动和退离 | [rotation_task.py](expert_v3/rotation_task.py) · [rotation_lookahead.py](expert_v3/rotation_lookahead.py) · [unified_rotation.py](expert_v3/unified_rotation.py) |
| 平移控制 | 先运行分阶段计划，再按需要做四接触前瞻、单步微调或请求旋转 | [translation_task.py](expert_v3/translation_task.py) · [contact_selection.py](expert_v3/contact_selection.py) · [joint_lookahead.py](src/joint_lookahead.py) |
| 执行与反馈 | 检查工作区边界，执行前瞻选出的推动，记录实测响应和无效接触 | [recovery.py](expert_v3/recovery.py) · [forward_expert.py](src/forward_expert.py) · [telemetry.py](expert_v3/telemetry.py) |
| 字母环境与模型 | 提供轮廓、接触点和推动响应，供同一控制器调用 | [T 环境](src/environment.py) · [T 标定](config) · [S 适配](S/t_aligned_adapter.py) · [A 适配](A/a_adapter.py) · [R 适配](R/r_adapter.py) |

## 测试范围与成功率

每个字母使用同一份 **28 个固定场景**。下表按初始朝向相对目标的**绝对偏差**汇总，合并正负方向。10° 和 35° 各有 2 场（每个方向 1 个种子），其余角度各有 4 场（每个方向 2 个种子）。±180° 对应同一几何朝向，两组使用不同种子。

| 字母 | 10° | 35° | 60° | 90° | 120° | 150° | 165° | 180° | 总成功率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T | 2/2 | 2/2 | 4/4 | 4/4 | 4/4 | 4/4 | 2/4 | 3/4 | **25/28 · 89.3%** |
| S | 2/2 | 2/2 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | **28/28 · 100%** |
| A | 1/2 | 2/2 | 4/4 | 4/4 | 2/4 | 4/4 | 4/4 | 3/4 | **24/28 · 85.7%** |
| R | 0/2 | 2/2 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | **26/28 · 92.9%** |

- **场景如何生成**　种子决定物体初始位置、目标位姿和 8 个桌面障碍物的位置。起点至目标的纵向距离采样为 105–150 毫米，另加 ±15 毫米的横向偏移。障碍物避开起点至目标的直线路径。重置完成后，只把物体的初始朝向设为指定偏差。每场以 20 Hz 控制，最多 2000 步。
- **怎样算成功**　物体保持直立、位于桌面上，俯视轮廓与目标的交并比（IoU）≥ 0.85，连续满足 10 步，结束时机械臂末端高度 ≥ 0.895 米。S、A、R 还要求相对指定目标朝向的误差 ≤ 5°；T 沿用原任务的重合度判据。
- **如何解读**　112 场中有 103 场成功，所有成功轨迹均在新建环境中逐步回放验证。成功率仅针对这批固定场景；其中包含开发阶段用过的种子。逐场结果同时保留成功与失败。[场景与种子清单](expert_v3/results/current/manifest.json) · [逐场成绩](expert_v3/results/current/summary.csv) · [轨迹与失败记录](expert_v3/results/current)

## 运行与复现

在仓库根目录、已安装项目依赖的 Python 环境中运行。输出目录使用新路径。

```bash
# 复现 S 的一个 −165° 场景
python expert_v3/run_expert.py --shape S --seed 10218 --angle -165 --output results/example_S

# 每个字母运行完整的 28 场测试
python expert_v3/benchmark_full.py --shapes T S A R --workers 4 --output results/evaluation
```

环境依赖见 [requirements.txt](requirements.txt)。单场运行入口是 [run_expert.py](expert_v3/run_expert.py)，批量评测与成功轨迹回放入口是 [benchmark_full.py](expert_v3/benchmark_full.py)。视觉示范采集、ACT 训练和闭环评估见 [ACT 指南](act/README.md)。
