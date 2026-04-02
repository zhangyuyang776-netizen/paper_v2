可以。先按**“先修基础通量包，再修界面真相源与界面残差，最后修运动学与初始条件”**的顺序走。这样最稳，因为后面的模块大量依赖前面给出的通量、界面量和参考态口径。当前审查报告里，唯一保留的显式偏差就是 `flux_liq.py` 的 **FL-2**，其余 9 个模块已记为一致。

# physics 修改路线

## 第 1 步：先修 `flux_liq.py`

**修改内容简要**

* 补上液相内部面扩散包的后验校验：`Σ_i J_i = 0`
* 在 `build_liquid_internal_diffusion_package()` 返回前，像气相一样立即调用 validator
* 只做“验证链补强”，不改液相 Fick 扩散主公式

**为什么先改**

* 这是当前 `physics` 唯一明确保留的偏差
* `energy_flux.py` 会直接消费液相扩散包；不先修这里，后面热通量和界面通量都在吃一个验证不完整的基础件

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`
* `paper_v1_code_architecture_and_coding_guideline_final.md`

---

## 第 2 步：再核并收 `energy_flux.py`

**修改内容简要**

* 确认并必要时补强 `q = -k∇T + Σ J_i h_i` 的统一入口
* 确保液相、气相都不省略扩散焓项
* 让它严格消费第 1 步已经校验过的 diffusion package，不在本模块偷偷补救上游错误

**为什么第二步改**

* 它直接建立在 `flux_liq.py / flux_gas.py` 的扩散通量包之上
* 热通量口径一旦定住，后面界面能量残差和单元能量残差才不会再反复返工

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`

---

## 第 3 步：再收 `flux_gas.py`

**修改内容简要**

* 主要做一致性复核，不预设一定要改
* 检查气相内部面 mixture-averaged 扩散、修正速度、远场 one-sided 梯度、远场上风对流是否与现有 `properties` 输出口径完全对齐
* 如果前两步对 diffusion/energy package 的数据合同做了微调，这里同步接口

**为什么放在这里**

* 它和 `flux_liq.py` 共同构成场内通量的“左右手”
* 先把液相那条唯一轻微问题修掉，再统一收气相，能避免两边验证逻辑继续不对称

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`
* `paper_v1_code_architecture_and_coding_guideline_final.md`

---

## 第 4 步：然后修 `interface_face.py`

**修改内容简要**

* 把它当成“界面唯一真相源”来收口
* 重点核查并固定：

  * 界面液/气温度梯度
  * 液相组分梯度、气相摩尔分数梯度
  * 界面扩散通量
  * 界面总焓通量输入
  * 与 `equilibrium.py`、`aggregator.py` 的字段和单位衔接
* 不在这里引入新的物理闭合，只做真相源集中与数据一致性

**为什么这时改**

* 它消费 `properties` 和内部面/界面通量口径
* 后面的 `interface_mass.py`、`interface_energy.py` 都依赖它，必须先定死

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`
* `paper_v1_code_architecture_and_coding_guideline_final.md`

---

## 第 5 步：接着修 `interface_mass.py`

**修改内容简要**

* 逐项核对并固定 Eq.(2.15)/(2.16)/(2.18)/(2.19) 的残差定义
* 明确保持“液侧主残差 + 气侧诊断”的单 `mpp` 策略
* 确保 `equilibrium.py` 输出的 `Yg_eq_full`、`latent`、`reference_pressure` 进入此模块时不被二次改义

**为什么在 `interface_face.py` 后面**

* `interface_mass.py` 依赖界面真相源给出的 `N_l/N_g/u_l/u_g`
* 先修它再修 `interface_face.py` 只会让你后面重写残差装配

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`
* 与 `properties/equilibrium.py` 对应的 Eq.(2.19) 口径说明

---

## 第 6 步：再修 `interface_energy.py`

**修改内容简要**

* 保持总焓通量连续性形式，不重写成别的样子
* 重点确认它与当前已通过的 `properties` 焓参考态合同、`energy_flux.py` 热通量合同完全对齐
* 只做接口和符号方向收口，不新增物理

**为什么这一步单独拿出来**

* 它虽然目前审查结论是“一致”，但属于**跨层最敏感模块**
* 前面 `energy_flux.py` 和 `interface_face.py` 一定要先稳定，否则这里最容易被误判成公式错，实际上只是上游口径飘了

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`
* 当前 `properties` 已验收的焓参考态合同

---

## 第 7 步：然后修 `flux_convective.py`

**修改内容简要**

* 核对 ALE 相对速度定义、上风选择和符号
* 确保它消费的是 `velocity_recovery.py` 给出的速度口径，而不是自己再定义一套
* 收口对气相远场和内部面对流的统一规则

**为什么放这里**

* 它依赖界面速度和面速度口径
* 比起扩散和界面残差，它更像“运动学消费端”，不适合放在最前面

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `velocity_recovery_guideline_final.md`
* `paper_v1_module_guideline_dependency_map_final.md`

---

## 第 8 步：再修 `velocity_recovery.py`

**修改内容简要**

* 核对 ALE 连续性递推恢复绝对质量流率/面速度的离散路径
* 固定液相从中心、气相从界面出发的恢复方向
* 确保输出能直接被 `flux_convective.py` 和 `radius_update.py` 消费

**为什么不是更早**

* 它虽然重要，但更像“由前面已确定的质量通量与界面量恢复运动学量”
* 先把界面质量、通量包和对流规则收稳，再修它，最少返工

**参考指导文件**

* `velocity_recovery_guideline_final.md`
* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `outer_inner_iteration_coupling_guideline_literature_aligned_v2.md`

---

## 第 9 步：接着修 `radius_update.py`

**修改内容简要**

* 固定 `ȧ = u_l + ṁ''/ρ_l` 的物理界面速度更新
* 明确它只负责**物理界面速度**，不在这里混入 outer accept/reject 或 remap 逻辑
* 确保和 `velocity_recovery.py`、`interface_mass.py` 的 `u_l_if_abs / mpp / rho_s_l` 口径一致

**为什么放在 `velocity_recovery.py` 后**

* 它直接消费液相侧界面速度和界面质量通量
* 先修半径更新、后修速度恢复，属于典型倒着装配

**参考指导文件**

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `velocity_recovery_guideline_final.md`
* `outer_inner_iteration_coupling_guideline_literature_aligned_v2.md`

---

## 第 10 步：最后修 `initial.py`

**修改内容简要**

* 核对 Eq.(2.20)/(2.21)/(2.22) 的初始场构造
* 确保初始 `Ts0 / mpp0 / Yg_seed / Yl0 / Td0` 与现在已经通过的 `properties`、`physics` 口径完全一致
* 不在这里提前塞 time-stepper 或外层迭代策略

**为什么最后改**

* 初值要匹配你前面已经收稳的通量、界面与运动学合同
* 先改初值、后改物理闭合，很容易造成“初值模块不断跟着别的模块改”

**参考指导文件**

* `paper_v1 Initialization and First-Step Guideline.md`
* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`

---

# 总的执行顺序

按这一条走就行：

**`flux_liq.py` → `energy_flux.py` → `flux_gas.py` → `interface_face.py` → `interface_mass.py` → `interface_energy.py` → `flux_convective.py` → `velocity_recovery.py` → `radius_update.py` → `initial.py`**

---

# 本阶段统一参考的指导文件列表

这几份会反复用到，先固定下来：

* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* `paper_v1 Initialization and First-Step Guideline.md`
* `velocity_recovery_guideline_final.md`
* `outer_inner_iteration_coupling_guideline_literature_aligned_v2.md`
* `paper_v1_module_guideline_dependency_map_final.md`
* `paper_v1_code_architecture_and_coding_guideline_final.md`

---

# 路线的原则

这套顺序背后的原则就一句话：

> **先修“会污染别人”的基础通量与界面真相源，再修消费这些量的界面残差、运动学和初始条件。**

这样做的好处很直接：

* 能先把当前唯一明确轻微问题 FL-2 收掉
* 后面改 `physics` 时，尽量避免同一个字段、符号和参考态在多个模块里来回返工

下一步最合适的动作，就是直接从 **`flux_liq.py`** 开始。
