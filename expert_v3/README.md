# expert_v3：按任务会话拆分的兼容重构

本版先验证接口重构不改变原版行为。唯一顶层是 `TaskManager`，不执行旧的 `StagedBaselineExpert.action` 或 `run_forward`。T/S 的环境、标定数据和底层接触物理控制复用原项目。

## 模块职责

| 文件 | 职责 |
| --- | --- |
| task_manager.py | 任务生命周期、旋转请求、总预算、成功/无进展结束、外层反馈记忆 |
| translation_task.py | 完整分阶段平移会话；计划受阻后继续四接触前瞻；多次接触不逐次返回顶层 |
| rotation_task.py | 完整独立旋转会话，拥有内部重试和退离；支持 Continuous / Arc |
| unified_rotation.py | 两种配置共用的接近、寻接触、推动、退离、抬升、响应更新实现 |
| contact_selection.py | 候选评分、实际接触失败过滤、调用原四接触前瞻，形成旋转请求 |
| state.py | 实际位姿、预算、终止评估、安全交接条件 |
| contracts.py | COMPLETE / BLOCKED / ROTATE / TERMINAL 返回协议 |
| telemetry.py | 报告内部接触反馈，不触发重新调度 |
| controller_factory.py | 原低层平移控制器参数，避免创建旧顶层调度器 |

```mermaid
flowchart TD
    A[顶层任务管理器] --> B{首次角度判断}
    B -->|小于15度| T[平移任务]
    B -->|15度及以上| R[旋转任务：Continuous或Arc]
    R --> R1[内部选点、多次接触、响应更新]
    R1 -->|会话完成并安全交接| T
    R1 -->|会话受阻| A
    T --> P[原分阶段计划及小角度补偿]
    P -->|计划受阻| L[四接触前瞻，执行首接触后重规划]
    L -->|平移仍适用| L
    L -->|明确旋转请求| A
    A -->|批准独立旋转| R
    T -->|成功、无候选或终止| A
    A --> Z[成功保存或记录失败]
```

接触报告与任务返回是两个不同接口。内部每次接触都更新原反馈模型并报告样本；顶层仅在会话返回、明确旋转请求或终止时重新调度。`transitions.json` 记录顶层进入会话，`contact_reports.json` 记录内部反馈，`events.json` 记录前瞻执行结果。

## 此次保持不变的策略

- 初始 `<15°` 走小角度路线，`15–60°` Continuous，`>60.05°` Arc；0.05° 是原版数值容差。
- 独立旋转目标仍为 **2.5°**。未混入12°交接、统一15°中断等新策略。
- 原版初始小角度与旋转后平移的配置差异继续保留。前者包含原细角度控制，后者保持 large_route / wide_angle_route 及禁用内部旋转重入的设置。
- 平移中的小角度修正保留在原低层控制器内，包括历史细角度旋转子模式；本版并未把这些动作全部改写成独立 Continuous/Arc。独立旋转会话由顶层管理。
- 分阶段控制与前瞻采用原有不同响应估计，各自按原时机更新；没有将不同物理含义的响应率强行合并。
- 前瞻阶段沿用原请求规则：有可用旋转时误差>18°优先旋转；无平移候选，或误差>6°且连续两次未改善时可请求旋转；旋转候选最低误差4.5°、剩余80步。不是所有时刻统一15°。
- 四接触前瞻是经验响应模型预测，实际只执行第一接触，测量后再规划；不是在MuJoCo中试走并回滚。
- 原连续6次无进展、35步保护预算、接触局部禁用及最终稳定成功标准保留。

因此本版是**调度接口和执行会话的整理**，不是宣称所有历史策略差异已经消除。后续若统一阈值、交接目标或响应记忆，应当独立对照实验。

## 运行

复用 Swin 环境，每个 T/S 场景在独立进程执行，防止 S 的几何适配影响 T。

```powershell
& C:\Users\27987\Desktop\Swin\swin_env\Scripts\python.exe F:\push_t_expert_time_unlimited\expert_v3\run_expert.py --shape S --seed 42000 --angle 10 --output F:\push_t_expert_time_unlimited\expert_v3\results\single_s_42000

& C:\Users\27987\Desktop\Swin\swin_env\Scripts\python.exe F:\push_t_expert_time_unlimited\expert_v3\benchmark_full.py --suite full --workers 3 --output F:\push_t_expert_time_unlimited\expert_v3\results\new_paired_run
```

输出目录须为新目录。默认每场2000步。完整测试每形状28场景：原4个seed及24个正负大角度场景，最大180°。S采用有向姿态标准，目标反转180°不视为成功。所有成功轨迹重新创建环境逐帧回放核验，不只检查最后一帧。
