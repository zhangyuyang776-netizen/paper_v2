可以，先别急着动代码。`properties` 这部分要按**“先修数据与基准，再修纯物性，再修界面平衡，最后收口接口”**的顺序来，不然你前面改完，后面又会把基准温度、压力口径、潜热口径重新打乱。眼看着像在推进，实际上是在原地打磨返工，这种工程戏码没必要再演一遍。

## 修改路线总览

### 第 1 步：先修 `liquid_db.py`

**内容概述**
先把液相数据库层的“参考态与 pressure bank 合同”收紧，确保后面所有液相焓、潜热、平衡计算都站在同一个基准上。这里优先改两类事：

* pressure bank 路径下，`T_ref` 必须与数据库全局参考温度严格一致
* 顶层 record 与 bank record 的字段语义统一，尤其是 `boiling_temperature` / `boiling_temperature_atm` 的命名和回填逻辑
* 保留当前 **Shomate-only** 冻结实现，不扩展 cp 模型分支
* 明确 `select_pressure_bank` 只是“选 bank”，不偷偷改变物理基准

**为什么先改它**
因为 `liquid.py`、`equilibrium.py` 都依赖它。数据库层不先定死，后面所有焓差、潜热、界面 Raoult/UNIFAC 都可能口径漂移。

**需要参考的指导文件**

* `paper_v1_module_guideline_dependency_map_final.md`
* `paper_v1_code_architecture_and_coding_guideline_final.md`
* 你的 Phase 2 properties 专项指导文件
* 主文献中与液相参考态、潜热基准相关的部分

---

### 第 2 步：再修 `liquid.py`

**内容概述**
这一层的目标不是“多做功能”，而是把**液相纯组分与混合物物性**严格绑到第 1 步修好的数据库合同上。重点改：

* 强制所有选中 pressure bank 的 `T_ref == 298.15 K`
* 液相比焓、混合焓、潜热相关路径统一使用同一参考态，不允许“只保证彼此相等，不保证等于规范值”
* 保留当前 `cp_model = shomate` 的冻结实现，不扩展备选模型
* 把温区检查的语义说清楚并做稳，当前仍按 `cp_T_range` 控制运行时有效区间，但不要让实现看起来像“已经完整覆盖 rho/k/mu 独立温区”
* 清理由 `T_ref` 不严导致的连锁问题，比如 Shomate 焓差构造的歧义

**为什么第二步改它**
因为 `equilibrium.py` 的潜热和界面平衡都要从这里拿液相焓、沸点、参考态；液相 backend 不先收紧，界面那边没法真正修干净。

**需要参考的指导文件**

* Phase 2 properties 专项指导文件
* `paper_v1_code_architecture_and_coding_guideline_final.md`
* `paper_v1_module_guideline_dependency_map_final.md`
* 主文献中液相焓、潜热、参考温度的定义口径

---

### 第 3 步：然后修 `equilibrium.py`

**内容概述**
这是 `properties` 里物理上最敏感的一步，应该在 liquid 基准完全统一后再动。重点改：

* 修正 UNIFAC 残差项分母方向错误，恢复为与标准公式一致的列求和路径
* 明确组合项到底采用“项目允许的简化形式”还是“严格 Fredenslund 标准形式”

  * 若项目冻结口径要求严格公式，就补全 `l_i` 修正项
  * 若项目接受简化，就删掉死代码并把实现写明白，别再半简化半残留
* 潜热正值检查从“硬失败”改成更符合物理区间与数值鲁棒性的校验，不要一脚把近临界合法状态踢出计算
* 保证界面平衡式、Raoult/活度系数、气液焓差三者使用同一参考压力和同一参考态
* 输出更清楚的 diagnostics，避免后面 interface BC 出问题时找不到到底是 `psat`、`gamma` 还是 `latent` 崩的

**为什么第三步改它**
因为它直接对应界面平衡闭合，属于 Eq.(2.19) 级别的核心模块；先于 `aggregator.py` 修掉，后面聚合层只负责“喂数据”，不再背物理锅。

**需要参考的指导文件**

* Phase 2 properties 专项指导文件
* `governing_equations_discretization_and_bc_guideline_final_v2.md`
* 主文献中 Eq.(2.19) 及其气液平衡闭合部分
* 若你的指导文件明确引用 Fredenslund 1975，则同时按那份公式核对

---

### 第 4 步：再修 `aggregator.py`

**内容概述**
到这一步再改聚合层，目的是把上面修好的 backend 合同真正落实到“状态 → 物性数组”的总入口。重点改：

* 去掉或限制 `gas_pressure=None -> reference_pressure` 这种静默回退
* 强制 `gas_pressure` 来自配置层 `P_inf` 或明确上游传参
* 聚合层只做 bulk liquid/gas props 聚合，不偷带 interface closure 的默认假设
* 对状态长度、网格长度、species 维度的防御校验再收紧，确保后续 assembly 拿到的是干净数组

**为什么第四步改它**
因为它是消费 `liquid.py` 和 `gas.py` 的统一入口。太早改会反复返工，太晚改又会把错误压力口径继续往后传。

**需要参考的指导文件**

* `paper_v1_module_guideline_dependency_map_final.md`
* `paper_v1_code_architecture_and_coding_guideline_final.md`
* 主文献中全域恒压 `P_inf` 的物理设定
* 你当前 `properties_code_review.md` 中 AG-1 的问题归纳，可当整改清单，不当物理依据

---

### 第 5 步：再收 `gas.py`

**内容概述**
`gas.py` 本身大体是稳的，所以不要把它当主战场。这里是“收口”，不是大修。重点改：

* 统一默认压力策略，避免 backend 自己偷偷退回 `reference_pressure`
* 明确哪些 API 必须显式给 `P`，哪些可以只在“构造时 reference contract 已冻结”条件下使用默认值
* 保持现有 Cantera 焓、cp、transport 主路径不变，不去重写已经基本正确的部分

**为什么放在第五步**
因为 `gas.py` 的大头不是公式错误，而是接口口径。这个应该跟 `aggregator.py` 一起收，而不是单独先折腾。

**需要参考的指导文件**

* Phase 2 properties 专项指导文件
* `paper_v1_code_architecture_and_coding_guideline_final.md`
* `paper_v1_module_guideline_dependency_map_final.md`

---

### 第 6 步：最后检查 `mix_rules.py`

**内容概述**
这个模块原则上最后动，而且只做两类事：

* 校验它与 `liquid.py` 当前冻结的 mixture 口径完全一致
* 若前几步改了输入约束或异常口径，就同步调整这里的验证、报错和边界处理

通常不建议在这一轮主动改混合规则公式本身，除非你在指导文件里明确发现它与规定方法不一致。否则很容易把“已经自洽的底层 helper”改成新的问题源。

**为什么最后改**
因为它是 helper 层，前面几步若改了 reference state、pressure-bank contract、mixture 输入约束，这里自然要跟着收尾；反过来先改它，意义不大。

**需要参考的指导文件**

* Phase 2 properties 专项指导文件
* `paper_v1_module_guideline_dependency_map_final.md`
* `paper_v1_code_architecture_and_coding_guideline_final.md`

---

## 建议的实际执行顺序

按文件顺序就用这一条，不要乱插：

**`liquid_db.py` → `liquid.py` → `equilibrium.py` → `aggregator.py` → `gas.py` → `mix_rules.py`**

---

## 每一步的目标边界

为了防止 codex 又开始热情洋溢地“顺手优化”一堆没冻结的东西，边界也先写死：

* **不扩展 cp 模型种类**，保持 **Shomate-only**
* **不改 mix rules 的主公式族**，除非指导文件明确要求
* **不把 interface physics 提前塞进 aggregator**
* **不在这轮改 assembly / physics / solver**
* 这轮只做 `properties` 内部的**物理口径修正、参考态统一、默认值收紧、异常与诊断收口**

---

## 你下一步最合适的工作方式

直接进入**第 1 步 `liquid_db.py`**。
也就是先让我给你一份：**`liquid_db.py` 的详细代码级修改方案 + 验收要点**。
