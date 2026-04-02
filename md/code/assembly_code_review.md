# `src/assembly/` 代码审查报告

**审查日期**：2026-03-24  
**审查范围**：`src/assembly/` 下全部 10 个模块  
**对照文件**：
- `governing_equations_discretization_and_bc_guideline_final_v2.md`
- `paper_v1 Initialization and First-Step Guideline.md`
- `velocity_recovery_guideline_final.md`
- `unknowns_strategy_guideline_final.md`
- `interface_block_unknowns_and_residuals_table_final.md`
- `outer_inner_iteration_coupling_guideline_literature_aligned_v2.md`
- `petsc_solver_and_parallel_architecture_guideline_final.md`
- `paper_v1_module_guideline_dependency_map_final.md`

**审查边界说明**：本报告以 `src/assembly/` 模块为直接审查对象，重点验证 assembly 层的残差/Jacobian 映射、调用链、一致性校验与 PETSc 预分配接口是否符合冻结指导文件。对于 `residual_interface.py` 所消费的上游物理包，如界面质量/能量残差 package 的公式正确性，本报告仅验证 assembly 接线与消费方式，不替代对 `physics/interface_*` 模块的独立物理审查。

---

## 一、模块清单

| 模块 | 职责 |
|------|------|
| `residual_liquid.py` | 液相守恒方程残差组装 |
| `residual_gas.py` | 气相守恒方程残差组装 |
| `residual_interface.py` | 界面条件 Eq.(2.15)–(2.19) 残差映射 |
| `residual_global.py` | 全局残差编排（单真相源流水线） |
| `jacobian_liquid.py` | 液相有限差分 Jacobian |
| `jacobian_gas.py` | 气相有限差分 Jacobian |
| `jacobian_interface.py` | 界面有限差分 Jacobian |
| `jacobian_global.py` | 全局 Jacobian 编排（共享缓存 + 合并校验） |
| `jacobian_pattern.py` | 全局 Jacobian 稀疏模式（CSR 构建） |
| `petsc_prealloc.py` | PETSc AIJ/MPIAIJ 预分配 |

---

## 二、残差组装审查

### 2.1 `residual_liquid.py`

#### ALE 时间项

时间项采用守恒形式：

```text
time_term = (ρh_new · V - enthalpy_old_content) / dt
```

与后向欧拉 ALE FVM 规定一致。✅

#### 界面面能量通量分拆

```python
conv_rhoh[-1] = (E_l_s - q_l_s) * area_if   # → -mpp·h_s_l·A
q_face[-1]    = q_l_s                       # 扩散部分
```

总界面能量通量 `E_l_s = -mpp·h_s_l·A + q_l_s·A` 被正确分拆为对流部分和扩散部分，符合界面面分裂规则。✅

#### 界面面组分通量分拆

```python
conv_rhoY_red[:, -1] = (N_l_red_if - J_l_red_if) * area_if   # → -mpp·Y_s_l·A
J_face_full[:, -1]   = J_l_full
```

与液相 Fick 扩散 + 守恒 ALE 形式一致。✅

**结论**：在 assembly 映射层面未见偏差。

---

### 2.2 `residual_gas.py`

#### 界面面能量通量分拆

```python
conv_rhoh[0] = (E_g_s - q_g_s) * area_if   # → -mpp·h_s_g·A
```

与气相一侧对称，正确。✅

#### 速度一致性校验

`residual_gas.py` 会对气相首界面的 ALE 质量通量与 `iface_face_pkg.G_g_if_abs` 做带容差一致性检查，并在不一致时抛出显式装配异常，而不是依赖裸 `assert`。这保证了速度恢复结果与界面真相源之间的接线一致性。✅

#### 远场边界

单侧梯度 + `ρh_inf` 上风插值，与冻结指导文件一致。✅

**结论**：assembly 层接线一致，未见残差消费路径错误。

---

### 2.3 `residual_interface.py`

`residual_interface.py` 的核心职责是将上游构造好的界面残差 package 映射到全局 `UnknownLayout` 行，并对 `iface_face_pkg` 与残差 package 之间的一致性进行交叉验证。

从 assembly 视角看：

| 行 | assembly 角色 |
|----|---------------|
| `Ts_row` | 消费上游能量残差 package，对应界面能量连续性行 |
| `mpp_row` | 消费液侧 Eq.(2.18) 主残差，保持 single-mpp 策略 |
| `Ys_l_rows` | 映射 Eq.(2.15) 对应的液相可凝组分行 |
| `Ys_g_rows` | 映射 Eq.(2.16)/(2.19) 对应的气相行 |

其中气侧 Eq.(2.18) 不作为第二条独立残差行，而是通过界面包构造逻辑仅保留为诊断量，这与冻结 unknowns 策略一致。✅

**结论**：assembly 映射层与 single-mpp 接线口径一致；物理公式本身仍依赖上游 `physics/interface_*` package 的正确性。

---

### 2.4 `residual_global.py`

#### 调用顺序

```text
build_bulk_props
  → build_interface_face_package
  → build_velocity_recovery_package
  → build_interface_mass_residual_package
  → build_interface_energy_residual_package
  → assemble_liquid_residual
  → assemble_interface_residual
  → assemble_gas_residual
```

其中液/界面/气三块共享同一个 `iface_face_pkg`，界面行仅消费上游 package，不在 assembly 层重新推导界面通量或梯度。✅

---

#### [RG-1] 中等：最终残差校验未验证 owned rows 的完整覆盖

当前 `residual_global.py` 的最终校验主要覆盖：

- 行号/值数组长度一致
- 数值有限
- 行号合法
- 无重复行

但它尚未像 `jacobian_global.py` 那样，对“当前 rank 预期拥有的 residual 行集合是否被完整覆盖”做精确检查。  
因此若某一残差块由于分支或接口问题静默漏装某个 owned row，当前 assembly 可能仍通过最终校验。

**影响**：这属于装配完整性与鲁棒性风险，不一定立刻造成物理错误，但会增加并行/复杂配置下的隐性故障排查成本。

**建议**：参照 `jacobian_global.py` 的最终模式校验方式，在 `residual_global.py` 增加 expected owned-row set 与实际 row set 的精确比对。

**结论**：主调用链符合单真相源与冻结几何口径，但最终残差完整性校验仍有覆盖性不足，见 `RG-1`。

---

## 三、Jacobian 组装审查

### 3.1 `jacobian_pattern.py`

#### 液相行模式

`_build_liquid_row_pattern` 采用累积前缀策略：格子 `n` 的行包含列集合 `{0..n, n+1, iface（仅最后格子）, gas0（仅最后格子）}`。

这与 ALE 速度恢复的物理耦合一致：

- 液相面 ALE 速度 `G_{n+1}` 经连续性递推 `G_{n+1} = G_n + C_n - S_n` 从中心向外积分
- 因此格子 `n` 的残差通过 ALE 速度间接依赖格子 `0..n`

模式在物理依赖上偏保守，不构成缺列问题。✅

#### 气相行模式

类似累积前缀：气相格子 `n` 依赖 `{iface, 0..n, n+1}`，气相格子 0 额外包含最后一个液相格子。✅

---

#### [JP-1] 轻微：界面行模式耦合所有液相格子

**位置**：`jacobian_pattern.py:142–143`

```python
def _build_interface_row_pattern(...):
    ...
    for liq_cell in range(mesh.n_liq):
        cols.update(_cell_liq_cols(layout, liq_cell))
```

物理上界面残差只需最后一个液相格子、全部界面未知量和第一个气相格子。当前实现把所有液相格子都纳入界面行模式，因此会带来：

1. 多余候选列求值
2. 多余零值 Jacobian 条目
3. PETSc 预分配随 `n_liq` 线性增加

该项不构成正确性缺陷，属于性能冗余。

---

### 3.2 `jacobian_liquid.py`

步长选择按变量类型分别施加绝对步长下界，整体逻辑与气相、界面 Jacobian 一致。✅

---

#### [JL-1] 中等：中心差分模式下缺少符号回退保护

**位置**：`jacobian_liquid.py:222`

`jacobian_liquid.py` 的 `_safe_perturb_and_evaluate` 在中心差分路径中仍允许符号回退，而 `jacobian_gas.py` / `jacobian_interface.py` 在 `use_central=True` 时已显式传入 `allow_sign_fallback=False`。

若加扰与减扰两侧出现不一致的符号回退或步长收缩，则可能形成既非标准前向差分、也非标准等步长中心差分的近似，误差阶次不再可控。

该项是 liquid 块特有的更严重问题：除了正负两侧可能独立 shrink 之外，它还允许符号翻转回退。

---

### 3.3 `jacobian_gas.py`

- 中心差分：已显式传入 `allow_sign_fallback=False`，正确禁止“+h 失败后翻到 -h'”这类符号回退。✅
- 但当前正负两侧扰动仍采用独立 shrink 机制，若两侧收缩次数不同，则可能出现 `h+ != h-` 的非对称中心差分，见 `JFD-2`。
- 前向差分：`allow_sign_fallback=True`，在单侧 FD 语义下合理。✅

### 3.4 `jacobian_interface.py`

- 中心差分：加扰和减扰均显式传入 `allow_sign_fallback=False`，正确禁止符号翻转回退。✅
- 但当前正负两侧仍为独立 shrink 路径，存在 `h+ != h-` 时退化为非对称中心差分的实现风险，见 `JFD-2`。
- 列分类覆盖液相末格、所有界面变量与气相首格，未见越界耦合。✅

---

#### [JFD-2] 轻微-中等：central mode 下左右扰动独立 shrink，可能退化为非对称中心差分

`jacobian_liquid.py`、`jacobian_gas.py`、`jacobian_interface.py` 在中心差分路径中，正负两侧扰动均可能因物性/状态域约束而发生步长收缩。

即使 gas/interface 已禁止符号回退，只要两侧 shrink 次数不同，仍可能出现 `h+ != h-`，从而实际使用：

\[
\frac{R(u+h_+) - R(u-h_-)}{h_+ + h_-}
\]

而不是标准等步长中心差分。

这不会必然导致错误 Jacobian，但会使“中心差分二阶”这一表述不再严格成立。其中 liquid 块还额外存在 `JL-1` 所述的符号翻转回退问题，因此更严重。

**建议**：

1. central mode 下要求两侧共用同一收缩后的步长幅值  
2. 若任一侧无法在该步长下评估成功，则显式降级为 one-sided FD 并记录诊断  
3. 不应将当前实现直接表述为“标准中心差分正确”

---

### 3.5 `jacobian_global.py`

#### 共享残差缓存

```python
_make_shared_block_residual_evaluator(..., cache_size=32)
```

三块 Jacobian（液/界面/气）共享一个 LRU 缓存，可减少跨块装配时对相同扰动向量的重复残差求值。✅

但由于缓存大小有限，且三个块按顺序装配，缓存收益取决于列访问顺序与 `cache_size`，**不能严格表述为“对每列只调用一次”**。  
更准确的结论应为：**共享缓存降低了重复求值概率，但不提供每列单次评估的强保证。**

#### 不重复三元组

若块边界处出现重复 `(row, col)` 条目，当前实现会立即抛出异常，而不是静默合并。✅

#### 最终模式校验

合并后所有三元组均针对 `JacobianPattern` 校验，且输出行集合必须与预期拥有行集合完全相等。✅

### 3.6 `petsc_prealloc.py`

- `d_nz` / `o_nz` 直接从冻结的 `JacobianPattern` 派生，无运行时稀疏性推断。✅
- `new_nonzero_allocation_err=True` 硬编码，防止模式外动态分配。✅
- `_extract_local_pattern_rows` 强制确保每行包含对角条目，防止 PETSc 因缺少对角元出错。✅

---

## 四、审查边界与结论口径

本报告的直接审查对象是 `src/assembly/`。对于残差/Jacobian 的正确性，本报告区分两层：

1. **assembly 映射层**：检查 package 消费、行列索引、调用链、单真相源、一致性校验、模式与预分配是否符合冻结口径
2. **upstream 物理包层**：检查界面质量/能量 package、自身通量公式、速度恢复与物性闭合是否物理正确

本报告对第 1 层给出较强结论；对第 2 层仅在调用接口层面做一致性确认，不替代上游 `physics/interface_*` 模块的独立审查。

---

## 五、综合评估

### 物理与数值方法符合性

| 模块 | 物理方法 / 实现角色 | 数值方案 | 符合状态 |
|------|---------------------|---------|---------|
| `residual_liquid` | ALE FVM + 液相界面通量分拆 | 后向欧拉，上风对流 | ✅ |
| `residual_gas` | ALE FVM + 气相界面通量消费 + 速度一致性校验 | 后向欧拉，上风对流 | ✅ |
| `residual_interface` | 上游界面残差 package 到 layout 的映射；single-mpp 接线一致 | 精确映射 | ✅（映射层） |
| `residual_global` | 单真相源 + 冻结几何调用链 | 正确调用链 | ✅（见 `RG-1`） |
| `jacobian_liquid` | 模式限定 FD，liquid 块中心差分存在符号回退问题 | 前向差分（默认） | ✅（见 `JL-1`） |
| `jacobian_gas` | 模式限定 FD，已禁符号回退 | 前向/中心差分 | 基本符合（见 `JFD-2`） |
| `jacobian_interface` | 模式限定 FD，已禁符号回退 | 前向/中心差分 | 基本符合（见 `JFD-2`） |
| `jacobian_global` | 三块组装 + 合并校验 + 有限共享缓存 | — | ✅（缓存收益表述需收口） |
| `jacobian_pattern` | 保守 CSR 模式构建 | CSR 构建 | ✅（见 `JP-1`） |
| `petsc_prealloc` | 冻结模式派生，无运行时推断 | `d_nz/o_nz` | ✅ |

### 发现汇总

| 编号 | 严重性 | 模块 | 描述 |
|------|--------|------|------|
| `JL-1` | **中等** | `jacobian_liquid.py` | 中心差分模式下缺少 `allow_sign_fallback=False` 保护，可能出现符号翻转回退，导致非标准差分 |
| `JP-1` | **轻微** | `jacobian_pattern.py` | 界面行模式包含所有液相格子，造成冗余列与多余预分配 |
| `JFD-2` | **轻微-中等** | `jacobian_liquid.py` / `jacobian_gas.py` / `jacobian_interface.py` | central mode 下左右扰动独立 shrink，可能导致 `h+ != h-`，从而退化为非对称中心差分 |
| `RG-1` | **中等** | `residual_global.py` | 最终残差校验未验证 expected owned rows 的完整覆盖，存在静默漏装行的鲁棒性风险 |

**最终结论**：

在本次对照的指导文件范围内，`src/assembly/` 主体实现与冻结的 single-mpp、单界面真相源、冻结几何 inner solve 等口径总体一致，未见明确的 assembly 映射层物理接线错误。

但本报告已确认 `JL-1`、`JP-1` 两项问题，并补充识别出 `JFD-2` 与 `RG-1` 两项此前未覆盖的实现/校验风险。

因此，更准确的结论应为：**assembly 主体方向正确，但并非“无不一致、无简化、无漏洞”**；尤其 `residual_interface.py` 所依赖的上游界面 package 的物理正确性，仍应结合 `physics/interface_*` 模块另行审查。
