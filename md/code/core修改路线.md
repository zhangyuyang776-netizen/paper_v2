可以，先给你一份**总览级修改路线**。先把主线定干净，免得后面一边补漏洞一边把接口再打烂一次。根据你最终版审查报告，当前 `core` 的问题集中在 **recovery 合同、state recovery 主链、remap 界面补全链、以及少量布局/初始化尾项**，优先级也已经很清楚了。

## 总体策略

这轮 `core` 改造建议按三条原则走：

1. **先修“合同层”再修“算法层”**
   先统一 `RecoveryConfig / config_schema / preprocess`，否则后面的 `state_recovery.py` 只能继续靠硬编码和临时口径拼。

2. **remap 走“显式依赖通道 + 现场派生界面参考态”主线**
   也就是优先修 `R-3`，让 `remap.py` 拿到 `thermo + P_inf` 或等价参考态，再去修 `R-1`。
   不建议把“往 `InterfaceState` 里硬塞一堆缓存热力学量”当第一主线。那样容易把状态对象搞成临时仓库，后面更难收。

3. **Phase B 布局修正放在 core 收尾，并标记为跨目录联动项**
   `layout.py` 的 `L-1` 虽然是 core 报告项，但它不是能孤零零修改然后假装世界和平的那种问题。它会牵到 `state_pack.py`，再往外还会牵到 assembly/jacobian/residual 的索引口径。当前应先把 recovery/remap 主链修好，再处理它。

---

## 需要修改的模块

### 第一组，先改的基础合同层

这组必须先动：

* `types.py`
* `config_schema.py`
* `preprocess.py`

#### 这组要改什么

**`types.py`**

* 重构 `RecoveryConfig`，按指导文件补齐 recovery 正式参数集合
* 清理现有 recovery 字段命名与语义，使其和指导文件一致
* 消除当前 dataclass 与 schema 之间的容差/下界合同冲突
* 为后续 recovery diagnostics 暴露准备正式类型出口
* `InterfaceState` 这轮只做**最小必要联动评估**，不把“缓存界面热力学态”作为首修主线

**`config_schema.py`**

* recovery 块同步扩展为与新 `RecoveryConfig` 一致
* 修正 `CS-3` 那类 schema 放行、dataclass 再拒绝的内部矛盾
* 把 recovery 显式参数真正变成 schema 合同，而不是写在指导文件里供人感动

**`preprocess.py`**

* 同步投影新的 recovery 配置合同
* 初始质量分数向量增加归一化与合法范围检查，修 `P-1`
* 为后续 recovery 主链预留显式输入通道的配置承接位

#### 为什么先改这组

因为 `S-6 / CS-1 / CS-2 / CS-3` 是结构级问题，不先修，`state_recovery.py` 里的 `minor-fix`、前向焓检查、完整 diagnostics 都没有正式参数来源。你总不能一边强调“严格按指导文件”，一边让关键阈值继续靠空气供电。

---

### 第二组，核心算法主链

第二步改：

* `state_recovery.py`
* `types.py`（联动）
* `preprocess.py`（轻联动）

#### 这组要改什么

**`state_recovery.py`**

* 把 recovery 改成**正式合同版**：

  * 加入 minor-fix 规则，修 `S-3`
  * 加入前向焓一致性检查，修 `S-4`
  * 恢复并填充 `Xg_full`，修 `S-5`
  * 完整化恢复后的统一合法性检查
* recovery diagnostics 不再只在内部生成后丢弃，修 `S-7`
* 显式化 HPY pressure 来源，修 `S-1`
* 补“历史温度优先”的正式输入通道，修 `S-2`

#### 这一步的接口建议

这里我建议**不要粗暴把现有 public API 直接改成固定返回 tuple**。
更稳的路线是：

* 保留当前 `recover_state_from_contents(...) -> State` 兼容口
* 新增一个“带 diagnostics 的正式接口”或结果对象
* 再让 `remap.py` 走新接口

这样能把 core 内部合同补齐，又不至于把后面调用链一次性炸开。

#### 这一组的目标

把 `state_recovery.py` 从“能跑的恢复器”升级成“符合指导文件的正式恢复器”。这一步修完后，`core` 的物理/数值主链才算真正站住。

---

### 第三组，remap 主链修正

第三步改：

* `remap.py`
* `state_recovery.py`（接口联动）
* `types.py`（如需极小联动）

#### 这组要改什么

**`remap.py`**

* 先修 `R-3`：给 remap 主链补上正式依赖通道
  也就是让 `_build_transferred_contents()` 或其上层路径能拿到：

  * `liquid_thermo`
  * `gas_thermo`
  * `P_inf`
  * 或等价界面热力学参考态对象
* 再修 `R-1`：把 newly exposed subvolume 的补全，从 bulk 端格态切换到旧时间层界面态主线
* 补 remap 相对守恒误差和诊断摘要，修 `R-2`

#### 这里的主线选择

这一步建议采用：

> **旧界面 `Ts/Ys` + 显式 thermo/P_inf -> 现场派生 `rho_s/h_s`**

而不是优先把 `hs_l/hs_g/rho_s_l/rho_s_g` 长期塞进 `InterfaceState` 作为唯一依赖来源。
原因很简单：前者更贴近指导文件，也更不容易引入“缓存态过期”问题。

#### 为什么 remap 放在 recovery 后

因为 remap 最终要把 conservative contents 恢复回 state。
如果 recovery 接口、diagnostics、pressure、历史温度种子都还没定，先改 remap 只会让你改两遍。人类很喜欢这种“先冲进去再返工”的表演，但没必要学。

---

### 第四组，轻微结构与初始化收尾

最后改：

* `layout.py`
* `state_pack.py`
* `preprocess.py`
* `types.py`（仅轻微补口）

#### 这组要改什么

**`layout.py`**

* 修 `L-1`，把 Phase B 界面块顺序改到指导文件口径

**`state_pack.py`**

* 跟随 `layout.py` 同步 pack/unpack 逻辑
* 这不是可选项。布局一变，打包解包不跟，等于主动制造错解

**`preprocess.py`**

* 完成初始 `Y` 检查收尾
* 同步所有新配置字段的 normalize / 投影一致性检查

**`types.py`**

* 仅处理轻微结构收口
* `T-1` 这项如果最终决定不缓存界面热力学参考态，可保留为“暂不扩字段”的有意识选择；若你后面决定为 remap 或 diagnostics 缓存界面参考态，再在这里补

#### 这一组为什么放最后

因为它们要么是尾项，要么是联动项。
尤其 `layout.py`，它不是现在最危险的问题，但它最擅长在你以为自己快收工的时候，顺手把别的目录也扯下水。

---

## 推荐修改顺序

我建议你后面按下面顺序展开模块级方案：

### 路线 A，主修顺序

1. `types.py`
2. `config_schema.py`
3. `preprocess.py`
4. `state_recovery.py`
5. `remap.py`
6. `layout.py`
7. `state_pack.py`
8. `preprocess.py` 收尾复核
9. `types.py` 收尾复核

这个顺序本质上就是：

**先合同 -> 再恢复 -> 再重映射 -> 最后处理布局和尾项**

这和你报告里给出的优先级主线是一致的，只是我把它翻成了真正可执行的模块路线。

---

## 哪些模块这轮不建议动

### 暂不改

* `grid.py`
* `config_loader.py`

原因也不复杂：

* 审查报告判它们与指导文件一致
* 当前核心矛盾不在这两处
* 现在去动，只会平白增加回归面

---

## 这轮总览的最终口径

### 必改模块

* `types.py`
* `config_schema.py`
* `preprocess.py`
* `state_recovery.py`
* `remap.py`
* `layout.py`
* `state_pack.py`

### 修改主轴

* **轴 1：recovery 合同统一**
* **轴 2：state recovery 正式化**
* **轴 3：remap 界面补全链修正**
* **轴 4：Phase B 布局与初始化收尾**

### 不建议的错误做法

* 不要先改 `layout.py`
* 不要先在 `InterfaceState` 里堆缓存热力学量，然后再考虑 remap 依赖通道
* 不要先修 `R-1`，却不先补 `R-3`
* 不要直接把 `recover_state_from_contents()` 改成破坏性返回型式，导致后面一串调用点重写

---

下一步最合适的，就是从 **`types.py + config_schema.py + preprocess.py` 的 recovery 合同统一** 开始，先把第一组做成正式代码级修改方案。
