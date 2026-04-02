# solvers_code_review.md

## 1. 审查说明

### 1.1 审查对象
本次审查对象为 `src/solvers/` 目录下模块，主要包括：

- `linesearch_guards.py`
- `nonlinear_context.py`
- `nonlinear_types.py`
- `outer_convergence.py`
- `outer_corrector.py`
- `outer_predictor.py`
- `petsc_linear.py`
- `petsc_snes.py`
- `step_acceptance.py`
- `timestepper.py`

### 1.2 对照指导文件
本次审查主要对照以下冻结指导文件：

- `outer_inner_iteration_coupling_guideline_literature_aligned_v2.md`
- `timestep_and_failure_policy_guideline_final_v2.md`
- `petsc_solver_and_parallel_architecture_guideline_final.md`
- `paper_v1 Initialization and First-Step Guideline.md`
- `paper_v1_module_guideline_dependency_map_final.md`

### 1.3 审查边界
本报告重点审查 `solvers/` 层是否与冻结的时间推进、outer/inner 耦合、PETSc 求解器组织方式、step acceptance 与 failure policy 保持一致。  
本报告不替代以下模块的独立物理/数值正确性审查：

- `core/`
- `properties/`
- `physics/`
- `assembly/`
- `parallel/`
- `driver/`
- `io/`

### 1.4 审查方式
本次审查为**静态代码审查**，并进行了基础语法级检查。  
本报告不包含完整工程环境下的动态数值验收结论；动态验收需在完整仓库中结合 assembly、parallel、driver、io 与 case 配置一并完成。

---

## 2. 总体结论

`solvers/` 主体架构与冻结指导文件**总体一致**，主要体现在：

- outer predictor / corrector / convergence 主链保持独立，未被 PETSc inner solve 侵占
- PETSc/SNES 被限定在 inner nonlinear solve 层，未替代时间步接受/拒绝与 rollback 策略
- line search guards、failure policy、step acceptance 已形成显式模块化组织
- first-step 入口未见另行发明特殊 predictor 公式
- 类型系统与 nonlinear context 方向上已显式化 `entry_source`、accepted state、outer/inner 入口语义

但当前 `solvers/` 仍存在以下问题：

- **1 项高优先级集成不完整问题**
- **2 项中等程度策略简化/偏差**
- **1 项轻微设计残留项**

因此，本次审查结论应表述为：

> `solvers/` 主体设计与冻结指导文件总体一致，但尚不能视为“完全无不一致、无简化、无漏洞”；仍需优先收敛一项默认主线集成不完整问题，并明确记录若干已知简化项。

---

## 3. 与指导文件一致的部分

### 3.1 outer / inner 主顺序基本一致
对照 `outer_inner_iteration_coupling_guideline_literature_aligned_v2.md`，当前 solver 主链未见明显偏离：

- predictor 作为时间步入口预测量存在，未被重复误用为每轮 outer_iter 的重新预测
- corrector 作为 outer 迭代中的修正环节存在
- outer convergence 仍围绕 `eps_dot_a` 一类收敛判据组织
- PETSc/SNES 作为 inner nonlinear solve 使用，而非直接取代 outer predictor-corrector 机制

### 3.2 first-step 未见特殊公式分支
对照 `paper_v1 Initialization and First-Step Guideline.md`，当前未见为 `step_id == 0` 额外发明一套与统一 predictor 不同的离散公式。  
这一点与“第一步也走统一时间推进口径”的约束一致。

### 3.3 PETSc 仍被限定在 inner solve 层
对照 `petsc_solver_and_parallel_architecture_guideline_final.md` 与 `timestep_and_failure_policy_guideline_final_v2.md`：

- outer predictor/corrector 仍由 `outer_*.py` 与 `timestepper.py` 组织
- PETSc 负责 inner nonlinear solve
- step acceptance / reject / retry / rollback 未被 PETSc 成功/失败标志直接替代

### 3.4 step acceptance / failure policy 已显式模块化
`step_acceptance.py`、`nonlinear_types.py`、`timestepper.py` 当前已形成相对清晰的失败分类、接受/拒绝逻辑与返回结果组织形式，这比早期“靠隐式约定传状态”的写法更可审查，也更符合冻结指导文件的分层口径。

### 3.5 line search guards 已进入显式可配置结构
`linesearch_guards.py` 与 `petsc_snes.py` 已形成显式 guard 接入链，而不是把保护逻辑散落在 SNES callback、solver wrapper、runtime 分支中。这一点与 PETSc solver guideline 的组织要求基本一致。

---

## 4. 发现汇总

| 编号 | 严重性 | 模块 | 类型 | 概述 |
|---|---|---|---|---|
| S1 | 高 | `timestepper.py`, `petsc_snes.py` | 不完整 / 集成漏洞 | 默认 residual/Jacobian 主线在 `outer_iter=0` 仍依赖外部 hook 或 current-mesh reference record，默认集成口径未完全封闭 |
| S2 | 中 | `petsc_snes.py` | 简化 / 与 guideline 不一致 | `use_ew=True` 当前不支持，未实现 guideline 推荐的 Eisenstat-Walker 路线 |
| S3 | 中 | `step_acceptance.py` | 策略简化 | accepted step 的默认 `accept_growth_factor=1.0`，相较 guideline 推荐的 `1.1` 更保守 |
| S4 | 轻 | `nonlinear_types.py`, `step_acceptance.py` | 设计残留 | `RETRY_SAME_DT` 在类型系统中存在，但当前 acceptance 决策中不可达 |

---

## 5. 详细问题说明

---

### S1. 默认 residual/Jacobian 主线在 `outer_iter=0` 仍依赖外部 hook 或 current-mesh reference record

#### 严重性
高

#### 涉及模块
- `timestepper.py`
- `petsc_snes.py`

#### 问题描述
当前 solver 主线在 `outer_iter=0` 场景下，默认 residual / Jacobian 装配并未形成完全自封闭的默认路径，而是仍然依赖以下外部信息之一：

- `ctx.transfer_in`
- `reference_state_current_mesh / reference_contents_current_mesh`
- 外部注入的 assembly hooks（如 `assemble_global_residual_from_layout_vector`、`build_all_residual_blocks_from_layout_vector`、`assemble_and_insert_global_jacobian` 等）

从现有组织方式看：

1. `timestepper.py` 在 outer_iter=0 时使用 `entry_source = ACCEPTED_TIME_LEVEL`，`transfer_in = None`
2. `ctx.meta` 中的若干 assembly / Jacobian hooks 仅在 `models.extra` 中存在时才会被注入
3. `petsc_snes.py` 的默认 residual builder / block residual builder / Jacobian builder 回退链路，并未保证在 `outer_iter=0`、无 hook 注入时一定可独立完成当前 mesh 上的 residual/Jacobian 评估

这意味着 solver mainline 虽然表面上提供了“默认路径”，但在集成层仍带有隐式前提：

> 必须有额外 hook 或 reference record 可用，否则默认串行主线可能在 outer_iter=0 即断裂。

#### 与指导文件的关系
这与冻结指导文件中“solver 主线应保持结构清晰且默认集成口径自洽”的目标不完全一致。  
虽然指导文件没有要求所有实现细节都内嵌在 solver 中，但当前状态下，solver 默认回退链路对外部注入的依赖仍偏重，属于**集成不完整**，而不是单纯的可扩展性设计。

#### 影响
该问题的直接风险包括：

- 更换集成入口时，outer_iter=0 可能因缺少 hook/reference 而无法构造 residual/Jacobian
- solver 默认主线“看起来可用”，但实际对外部 glue code 有隐藏依赖
- 审查和验收时难以界定“solver 是否真正可单独工作”

#### 建议
建议在下一轮修正中，二选一明确收口：

**方案 A：补齐 solver 默认主线**
- 在 `outer_iter=0` 入口显式提供 current-mesh reference state / contents
- 或由 `timestepper.py` 统一组装 solver 所需的最小 reference record
- 使 `petsc_snes.py` 的默认 residual/Jacobian 回退链路在无额外 hook 时也能工作

**方案 B：显式声明 hook 依赖为强制契约**
- 不再伪装存在完整默认路径
- 在 solver context 构造阶段明确要求这些 hooks 为必需项
- 将其纳入接口契约与配置验收，而非作为“可选 extra”

#### 建议验收标准
- 在无 `models.extra[...]` 自定义 hook 的情况下，outer_iter=0 能成功完成 residual/Jacobian 构造  
  **或**
- 在 solver 启动前明确抛出“缺少必需 hook”的契约错误，并将其视为显式接口要求，而非运行时偶发失败

---

### S2. `use_ew=True` 当前不支持，未实现 guideline 推荐的 Eisenstat-Walker 路线

#### 严重性
中

#### 涉及模块
- `petsc_snes.py`

#### 问题描述
`petsc_solver_and_parallel_architecture_guideline_final.md` 明确推荐或允许采用 Eisenstat-Walker 策略作为 inner nonlinear solve 过程中线性求解自适应控制的一部分。  
但当前 `petsc_snes.py` 中，`use_ew=True` 仍处于不支持状态。

#### 与指导文件的关系
这属于明确的**已知简化项**：

- 指导文件允许 / 推荐
- 当前代码未实现
- 并且不是 silent deviation，而是显式禁用

#### 影响
- solver 的线性求解自适应能力较 guideline 推荐口径更保守
- inner 迭代性能和鲁棒性可能受限
- 审查报告中必须如实记录为“未实现的推荐特性”，不能按“已对齐”处理

#### 建议
- 若近期以主线收敛为优先，可先保留为已知简化项
- 若进入 solver 收口阶段，建议补齐 `use_ew=True` 的受控支持路径，并纳入 SNES config 解析和验收

#### 建议验收标准
- `use_ew=False` 行为保持不变
- `use_ew=True` 时，SNES 配置链能正确接入 Eisenstat-Walker 相关设置
- 提供至少 1 个 smoke / config-level 单元测试验证配置生效

---

### S3. accepted step 的默认 dt 增长策略偏保守，未按 guideline 默认 1.1 放大

#### 严重性
中

#### 涉及模块
- `step_acceptance.py`

#### 问题描述
`timestep_and_failure_policy_guideline_final_v2.md` 推荐 accepted step 后采用：
- `dt_new = min(1.1 * dt, dt_max)`

而当前 `step_acceptance.py` 默认的 `accept_growth_factor` 为 `1.0`。  
这意味着若配置文件未显式覆盖，accepted step 后的 dt 默认不会增长。

#### 与指导文件的关系
这是**默认策略层面的简化**，不属于数学错误，但属于与 guideline 默认值不一致。

#### 影响
- 时间推进策略比 guideline 推荐更保守
- 默认计算效率可能偏低
- 如果项目后续用“默认配置”做 smoke / acceptance，表现会与文档预期不一致

#### 建议
- 若希望严格贴齐 guideline，建议将默认 `accept_growth_factor` 调整为 `1.1`
- 若出于保守考虑故意使用 `1.0`，建议在文档/配置说明中显式声明，避免误判为已对齐 guideline 默认策略

#### 建议验收标准
- 默认配置下 accepted step 后 dt 增长行为与文档约定一致  
  **或**
- 文档中明确标注当前实现采用更保守的 `1.0` 默认策略，作为已知偏差项

---

### S4. `RETRY_SAME_DT` 在类型系统中存在，但当前 acceptance 决策中不可达

#### 严重性
轻

#### 涉及模块
- `nonlinear_types.py`
- `step_acceptance.py`

#### 问题描述
`nonlinear_types.py` 中定义了 `StepAction.RETRY_SAME_DT`，但从当前 `step_acceptance.py` 主决策逻辑看，实际可返回的动作主要是：

- `ACCEPT`
- `RETRY_REDUCED_DT`
- `FATAL_STOP`

也就是说，`RETRY_SAME_DT` 目前仍是一个**未接入实际 acceptance policy 的保留动作**。

#### 与指导文件的关系
这不构成指导文件冲突，但属于设计与实现之间的轻微不对齐：  
类型系统保留了该动作，实际策略却没有路径走到它。

#### 影响
- 增加阅读成本
- 容易让后续开发者误以为 same-dt retry 已实现
- 增加日志、状态机、测试时的无效分支

#### 建议
二选一收口即可：

- **保留**：明确在 future work / TODO 中说明 same-dt retry 预留但未实现
- **删除**：若短期不会支持 same-dt retry，则从类型系统中去掉该动作，避免伪接口

#### 建议验收标准
- 类型定义与 acceptance 决策动作集合保持一致
- 文档中不再出现“名义存在但实际不可达”的状态动作

---

## 6. 当前未发现的严重问题

以下内容在本轮静态审查中**未见明显问题**：

### 6.1 predictor / corrector 主顺序未被 PETSc 侵占
未见将 outer predictor-corrector 简化为“完全依赖 SNES 成功/失败”的情况。

### 6.2 reject / rollback / retry 策略未被省掉
`timestepper.py` 与 `step_acceptance.py` 仍保留时间步接受/拒绝控制，而非把时间步管理隐式委托给 nonlinear solver。

### 6.3 line search guard 接入链未断线
`linesearch_guards.py` 的保护逻辑是有显式接入点的，而非仅作为孤立工具函数存在。

### 6.4 solver 层未见重新引入 `Rd` 进入 inner unknowns
当前 solver 组织方式未见回退到“在 inner solve 中重新引入 `Rd`”的违约设计。

---

## 7. 审查结论建议写法

不建议将本轮 `solvers/` 审查结论写成：

> “solvers 完全一致，无简化，无漏洞”

更准确、可落地的结论建议为：

> `solvers/` 主体设计与冻结指导文件总体一致，outer/inner 主顺序、PETSc inner solve 边界、step acceptance / rollback 主链未见明显偏离；但当前仍存在一项高优先级集成不完整问题（默认 residual/Jacobian 主线在 `outer_iter=0` 对外部 hook 或 current-mesh reference record 仍有隐式依赖），以及若干中等/轻微的已知简化与设计残留项（如 `use_ew` 未实现、accepted dt 默认不增长、`RETRY_SAME_DT` 未接入实际决策）。因此，`solvers/` 可视为主体方向正确，但尚不宜直接判定为“完全收口”。

---

## 8. 建议的后续动作

### 8.1 优先级建议
建议按以下顺序处理：

1. **优先修复 S1**
2. 再决定：
   - 将 S2 / S3 / S4 作为已知简化项记录并带入下一阶段
   - 或一并收口，形成 solver 完整收敛版本

### 8.2 若进入下一轮修正，建议验收重点
- outer_iter=0 时默认 residual/Jacobian 主线是否真正自封闭
- `use_ew=True` 是否支持或是否被正式记录为已知不支持项
- accepted dt 默认策略是否与 guideline 默认值一致
- `StepAction` 枚举与 acceptance 实际输出动作集合是否一致

---

## 9. 最终结论

本轮静态审查认为：

- `solvers/` 主体架构与冻结指导文件总体一致
- 未发现需要推翻 solver 总体设计路线的结构性错误
- 但当前仍存在一项高优先级集成不完整问题，以及若干中等/轻微的已知简化与设计残留项

因此，`solvers/` 当前应被定性为：

> **主体正确，但未完全收口。**
