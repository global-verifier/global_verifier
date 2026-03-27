# Deferred Active Probing 设计说明

## 1. 背景与目标

### 1.1 Reviewer 指出的问题

当前 GLOVE 的核心论点是：当 memory 和 fresh observation 出现冲突时，系统通过 active probing 来验证并更新 memory。

Reviewer 的质疑点是：

> GLOVE rely quite heavily on being able to revisit or replay the same state-action pair for active probing.

这个问题是成立的。无论是论文叙述，还是当前代码实现，默认都更偏向下面这个假设：

- 当某条经验可疑时，系统可以重新回到同一个 `state`；
- 然后再次执行同一个 `action`；
- 再用多次重复执行或重放结果来判断旧 memory 是否过时。

这个假设在 WebShop / FrozenLake / MountainCar 这种可控 benchmark 上比较自然，但在更开放、更部分不可逆、或者无法稳定重放的场景下，会显得偏强。

### 1.2 本次修改的目标

本次设计不是推翻 GLOVE，而是**放宽 GLOVE 对“立即可重放（immediate replayability）”的依赖**。

核心想法：

- 如果当前无法可靠复现某个可疑的 `state-action` 上下文，
- 就不要立刻做 active probe，
- 而是把这个 `state` 标记为一个 **待延迟验证状态**；
- 未来一旦 agent 自然再次到达这个 `state`，
- 就在该状态上**有意识地分配 verification budget** 给那个可疑 action 或候选 action 集合，
- 暂时不信任旧 memory，
- 收集未来若干次自然访问中的 fresh samples，
- 当累计达到 `alpha` 后，再完成 memory realignment。

这个机制本文档称为：

- **Deferred Active Probing**
- 中文可称为：**延迟式主动探测** / **跨时间展开的主动探测**

---

## 2. 这仍然是 Active Probing，而不是被动重学

这是这次设计里最关键的概念边界。

### 2.1 不是下面这种

如果系统只是：

- 发现某个 state 可疑，
- 然后以后再遇到这个 state 时，
- 完全放任 agent 自己探索，
- 没有标记、没有预算、没有候选 action、没有停止条件，

那这更像：

- passive exploration
- online relearning
- state-level forgetting 后重新学习

这不再是原论文语义下的 active probing。

### 2.2 我们选择的是下面这种

我们选择的版本是：

- 系统显式标记某个 `state` 为 `pending verification`；
- 系统记录该 state 对应的可疑 action 或候选 action 集；
- 系统在未来再次到达该 state 时，显式关闭旧 memory 的影响；
- 系统有意识地把 `alpha` 的验证预算分配给这些 action；
- 系统跟踪采样次数、结果分布、完成条件；
- 系统在达到预算后主动更新 memory。

因此，这依然是 active probing，只不过：

- 不是 **immediate active probing**
- 而是 **deferred active probing**

也可以理解为：

> GLOVE 的 active probe 不再要求“立刻在当前回合重放”，而是允许“在未来多次自然重访中完成同一验证过程”。

这正是对 reviewer concern 的直接回应。

---

## 3. 对当前 GLOVE 的重新表述

修改后的 GLOVE 可以这样概括：

1. 当 memory 与当前环境 evidence 冲突时，优先尝试当前的 replay-based verification。
2. 如果 replay feasible，则沿用当前思路，立即验证、立即更新。
3. 如果 replay infeasible，则不强制重放，而是：
   - 标记 state；
   - 暂停信任该 state 上的旧 memory；
   - 在未来自然重访时执行 deferred active probing；
   - 用跨时间累积到的 `alpha` 个 fresh samples 来更新 memory。

因此，GLOVE 的假设从：

- **must immediately replay the same state-action pair**

放宽为：

- **can either immediately replay, or eventually re-encounter the same effective state context**

这会让方法在 rebuttal 和改稿时更有解释力。

---

## 4. 当前代码中的相关位置

本节用于后续实现时快速定位。

### 4.1 当前 replay-dependent 的关键逻辑

代码主入口：

- [explorer.py](/home/xingkun/global_verifier/explorer.py)

当前和 replay 强相关的逻辑主要在：

- `Explorer.refine_experience()`
- `Explorer.resolve_all_exp_conflict_st()`
- `Explorer.remove_false_exp()`
- `BaseEnvAdaptor.reconstruct_st()`
- `BaseEnvAdaptor.reconstruct_st1()`

当前 `conflict_soultion = "st"` 时的核心逻辑是：

1. 找 conflict states；
2. 对这些 state 上的相关 experiences 逐条执行 `reconstruct_st1(exp)`；
3. 如果 `st1` 不能复现，则直接 deprecate experience。

这条路径的含义是：

- 只要当前重放不能成立，就立即判旧 memory 无效。

这对 benchmark 很有效，但 reviewer 指出的弱点就在这里：

- 它默认了“当前就应该能重放出来”。

### 4.2 当前 retrieval / decision 逻辑

关键路径：

- `Explorer.execute_step()`
- `exp_backend/*.py`
- `env_adaptors/adaptor_prompt_factory.py`

当前逻辑是：

1. 到达 state；
2. 检索该 state 的 memory；
3. 把 memory 填进 prompt；
4. 让 agent 决策；
5. 执行动作并记录经验。

这意味着：

- 一旦某个 state 上的旧 memory 可疑但还没被清掉，
- 它仍然会污染 agent 的后续决策。

Deferred Active Probing 的核心之一，就是在 `pending verification state` 上**暂时阻断这种污染**。

---

## 5. 新机制的总体定义

## 5.1 三种验证结果

对每条可疑经验 `exp = (st, a, st1)`，验证结果应明确区分为三类：

### A. Replay Confirmed Valid

含义：

- 可以回到 `st`；
- 执行 `a` 后也能稳定得到记录的 `st1`。

处理：

- 保留 memory；
- 不做 deferred probing。

### B. Replay Confirmed Invalid

含义：

- 可以回到 `st`；
- 可以执行 `a`；
- 但执行后得到的结果不再是原来的 `st1`。

处理：

- 说明这是一个可验证的 stale memory；
- 直接按当前 GLOVE 路径处理；
- 立即 deprecate 旧 experience；
- 如有需要可以立即做 active probing 或用现有冲突解决逻辑处理。

### C. Replay Infeasible

含义：

- 当前不能稳定回到 `st`；
- 或无法可靠构造该 state-action context；
- 或 replay 过程本身不稳定，不足以支持立即验证。

处理：

- **不直接用这次失败来判定旧 memory 为假**；
- 改为创建一个 **Deferred Probe Task**；
- 等未来自然再遇到该 state 时完成验证。

这三类结果必须在实现里显式分开。

---

## 6. 本次修改的核心机制

## 6.1 Deferred Probe Task

当出现 `Replay Infeasible` 时，不直接删除 memory，而是创建一个任务对象：

- 一个 task 绑定到某个标准化后的 `state_key`
- 记录这个 state 为什么被怀疑
- 记录需要验证的 `candidate_actions`
- 记录 `alpha` 预算
- 记录目前已经采到多少 fresh samples

### 建议的数据结构

建议新增单独存储文件：

- `storage/deferred_probe_store.json`

建议 schema：

```json
{
  "<state_key>": {
    "state": { "...": "..." },
    "status": "pending",
    "created_at": "2026-03-27_00:00:00",
    "updated_at": "2026-03-27_00:00:00",
    "reason": "replay_infeasible",
    "source_exp_ids": [
      "exp_a",
      "exp_b"
    ],
    "candidate_actions": {
      "click[e-3-x]": {
        "target_alpha": 10,
        "n_samples": 0,
        "sample_exp_ids": [],
        "outcome_hist": {},
        "status": "pending"
      },
      "click[g-5-x]": {
        "target_alpha": 10,
        "n_samples": 0,
        "sample_exp_ids": [],
        "outcome_hist": {},
        "status": "pending"
      }
    },
    "memory_block_mode": "block_all_memory_for_this_state",
    "resolution_policy": "verify_then_realign"
  }
}
```

其中：

- `state_key` 建议直接复用当前 `BaseEnvAdaptor.get_state_str(state)`；
- `candidate_actions` 是这次 deferred probing 的核心；
- `outcome_hist` 用于统计未来采样分布；
- `source_exp_ids` 用于后续 deprecate 老经验。

---

## 6.2 候选 action 的定义

这部分需要尽量保守，不要一上来做得太开放。

### v1 推荐规则

当某个 state 被标记后，`candidate_actions` 优先来自：

1. 当前 conflict group 中已经出现过的 actions；
2. 触发 replay infeasible 的那条 experience 的 action；
3. 同一 state 上历史上已有的其它 actions（可选，但不建议第一版默认打开）。

### v1 推荐最小实现

第一版建议：

- 只使用**已知可疑 action 集**；
- 不在该 state 上做无限制开放式探索；
- 不把整个 action space 都当成验证对象。

原因：

- 这样更符合“对特定旧 memory 做验证”的原始 GLOVE 语义；
- 更容易和 paper 中 `(s, a)` 级别的 probing 对齐；
- 更容易控制 `alpha` 的含义。

---

## 6.3 到达 pending state 时的在线行为

这是实现上的核心行为定义。

### 当 agent 再次到达某个 pending state `s` 时：

系统应执行下面的流程：

1. 识别 `s` 属于 `pending verification`；
2. **暂时不使用该 state 上的旧 memory**；
3. 根据 deferred probe task，为这个 state 选出当前应优先验证的 candidate action；
4. 用一个专门的 probe prompt 让 agent 在**不依赖旧 memory**的前提下，对该 candidate action 做验证；
5. 执行动作并记录 fresh sample；
6. 更新该 action 的 `n_samples` 和 `outcome_hist`；
7. 当 `n_samples >= alpha` 时，触发该 action 的 verification resolution。

### 关于“让 agent 自己决定”和“预算分配”的平衡

这次设计里，不能简单地完全放任 agent 自由探索，否则会退化为 passive relearning。

因此推荐采用下面这个折中定义：

- **旧 memory 不再参与该 state 的 prompt**
- 但 verifier 会明确告诉 agent：
  - 当前 state 正在 verification；
  - 现在优先测试哪个 candidate action；
  - 当前是第几次 probe；
  - 这一步的目标是验证，而不是利用旧 memory 直接 exploit。

### v1 推荐实现策略

建议使用：

- **soft prompt guidance + weak enforcement**

具体来说：

1. prompt 中显式写明“ignore historical memory at this state”；
2. prompt 中显式写明“priority candidate action is X”；
3. 如果模型输出：
   - 是 `candidate_actions` 中的 action，则接受；
   - 不是 candidate action，则重试一次更强 prompt；
4. 如果二次仍不配合，可在 v1 中直接 fallback 到 scheduler 选定的 candidate action。

这样做的理由是：

- 保留“agent 参与决策”的表述；
- 同时确保 verification budget 真正被分配到目标 action 上；
- 避免退化成随机探索。

---

## 6.4 `alpha` 的含义

为了和原 paper 的 Theorem 4.2 语义尽量一致，这里建议：

- `alpha` 仍然定义为**每个待验证 `(s, a)` 对的验证样本数目标**。

也就是说：

- 若 state `s` 下有两个 candidate actions：`a1, a2`
- 那么应该分别维护：
  - `n_samples(s, a1)`
  - `n_samples(s, a2)`

并分别在达到 `alpha` 后完成各自的验证。

### 不建议的定义

第一版不建议把 `alpha` 定义成：

- 某个 state 的总访问次数
- 或多个 actions 共享的一次性总预算

原因：

- 会模糊与 paper 中 `(s, a)` probing 的对应关系；
- 后续分析也会很难解释。

---

## 7. Deferred Probing 完成后的更新规则

## 7.1 何时视为“已完成验证”

对每个 candidate action `a`：

- 当 `n_samples(s, a) >= alpha` 时，
- 就可以认为该 `(s, a)` 已经积累了足够 fresh evidence。

## 7.2 如何更新 memory

对于已完成验证的 `(s, a)`，建议：

1. 找出所有旧的、与 `(s, a)` 对应的 stale experiences；
2. 将它们移动到 deprecated store；
3. 用 deferred probing 期间采到的新样本更新 memory。

### 如果环境表现为确定性

如果 `alpha` 次样本都给出同一个 `st1`：

- 只保留一个新的 canonical experience；
- 可附加 metadata：
  - `verification_mode = "deferred_probe"`
  - `probe_count = alpha`

### 如果环境表现为随机性

如果 `alpha` 次样本得到多个不同 outcome：

- 复用当前已有的 `probability` 机制；
- 将结果写成 probability-weighted experiences；
- 可直接参考当前 [explorer.py](/home/xingkun/global_verifier/explorer.py) 中 `mdp` 分支的存储形式。

这意味着当前代码里已有的：

- `probability`
- `theta`
- `mdp` 风格经验表达

都可以复用。

---

## 7.3 state 何时解除标记

建议规则：

- 当该 state 下所有 candidate actions 都完成验证后，
- 将该 state 从 `pending verification` 中移除。

也可以附加一个简化规则：

- 如果本轮只标记了一个 action，那么该 action 验证完成后即可解除 state 标记。

第一版建议用简单规则，不要引入太多复杂状态。

---

## 8. 与当前代码的结合方式

## 8.1 建议新增的概念

建议新增两个概念：

### A. Deferred Probe Store

用于存 pending tasks。

### B. State Quarantine / Memory Suppression

用于在 pending state 上禁用旧 memory。

---

## 8.2 建议修改点

以下是后续实现时建议优先修改的文件。

### 1. [explorer.py](/home/xingkun/global_verifier/explorer.py)

需要修改/新增的能力：

- 在 `remove_false_exp()` 中区分：
  - replay confirmed invalid
  - replay infeasible
- 对 replay infeasible 走 `mark_state_for_deferred_probe()`
- 在 `execute_step()` 中识别当前 state 是否 pending
- 若 pending，则走 deferred probing 路径
- 在 step 后记录 sample 并检查是否达到 `alpha`

### 2. [exp_backend/base_exp_backend.py](/home/xingkun/global_verifier/exp_backend/base_exp_backend.py)

建议新增：

- deferred probe store 的加载和保存
- 根据 `state_key` 查询 pending task
- 标记、更新、完成、清除 task 的工具函数

### 3. [env_adaptors/adaptor_prompt_factory.py](/home/xingkun/global_verifier/env_adaptors/adaptor_prompt_factory.py)

建议新增：

- 针对 WebShop / FrozenLake / MountainCar 的 `probe prompt` 片段

这些 prompt 至少要显式表达：

- 当前 state 正在 verification
- 不要使用该 state 的历史 memory
- 当前优先验证的 candidate action 是什么
- 当前 probe 进度是多少

### 4. [utils.py](/home/xingkun/global_verifier/utils.py)

可选新增：

- 状态 key / action key 的辅助函数
- deferred probe 的日志辅助函数

---

## 8.3 本次修改不建议改动的部分

为了保证后续 A/B 对比干净，第一版不建议改：

- CLI 命令接口
- baseline memory backend 选择方式
- `run_webshop_cli.py` 的命令行参数
- 现有 `explorer_summary.csv` 的列格式

原因：

- 用户明确希望之后能用**同一个命令**跑；
- 所以 v1 最好做到：
  - `python run_webshop_cli.py --use-memory true --model-name gpt-4o --memory-env vanilla --use-global-verifier true`
  - 命令完全不变
  - 只是内部 verifier 逻辑改变。

---

## 9. 建议的状态机

每个被标记 state 的状态机建议如下：

### `pending`

- 已标记；
- 尚未完成 `alpha`；
- 旧 memory 继续被屏蔽。

### `resolving`

- 某个 action 已经达到 `alpha`；
- 正在写入新 memory / 废弃旧 memory。

### `resolved`

- 该 state 下目标 action 都已完成验证；
- state 标记被清除；
- retrieval 恢复正常。

### `abandoned`（可选）

- 长时间没有再次访问到该 state；
- 或环境改变过大，当前 task 不再 relevant。

第一版可以先不实现 `abandoned`，避免过度复杂。

---

## 10. Logging 与可观测性要求

这次修改必须强化日志，否则后面很难解释它到底是不是在“deferred active probing”。

建议新增如下日志标签：

- `[DEFERRED_PROBE][MARK]`
- `[DEFERRED_PROBE][VISIT]`
- `[DEFERRED_PROBE][MEMORY_BLOCKED]`
- `[DEFERRED_PROBE][ACTION_TARGET]`
- `[DEFERRED_PROBE][SAMPLE]`
- `[DEFERRED_PROBE][ALPHA_REACHED]`
- `[DEFERRED_PROBE][RESOLVE]`
- `[DEFERRED_PROBE][CLEAR]`

建议记录的字段：

- `state_key`
- `candidate_action`
- `n_samples / alpha`
- `sampled_next_state_key`
- `source_exp_ids`
- `new_exp_ids`
- `deprecated_exp_ids`

这样后面才能清楚展示：

- 这个 state 是什么时候被标记的；
- 之后什么时候又被遇到；
- verification budget 是怎么被消耗掉的；
- 最终是如何 realign memory 的。

---

## 11. 实验与对比要求

## 11.1 用户指定的命令

修改后必须保证下面这条命令仍然可直接运行：

```bash
python run_webshop_cli.py --use-memory true --model-name gpt-4o --memory-env vanilla --use-global-verifier true
```

## 11.2 当前 baseline 文件

当前参考文件是：

- [explorer_summary.csv](/home/xingkun/global_verifier/log_webshop_gpt-4o_vanilla_True_True/log/explorer_summary.csv)

但需要注意：

- 当前这个 csv 已经不是一个干净的 60-episode 单次运行文件；
- 它目前包含追加历史；
- 当前行数不是严格的 `3 * 20 = 60`。

因此：

### 结论

**不能直接在同一个目录继续 append，再拿结果做严格 A/B。**

---

## 11.3 对比实验的建议做法

在修改代码之前，先保留当前 baseline：

```bash
mv log_webshop_gpt-4o_vanilla_True_True log_webshop_gpt-4o_vanilla_True_True_baseline_20260327
```

然后再运行同一条命令：

```bash
python run_webshop_cli.py --use-memory true --model-name gpt-4o --memory-env vanilla --use-global-verifier true
```

这样新跑出来的目录仍叫：

- `log_webshop_gpt-4o_vanilla_True_True`

命令保持不变，但 baseline 与 modified 结果分开保存。

如果不想改目录名，也可以先整体备份旧目录，再清空原目录。

---

## 11.4 必须比较的指标

建议至少比较下面这些指标。

### A. 主结果指标

来自 `explorer_summary.csv`：

- 每个 episode 的 `final_score`
- 每 20 个 episode 的平均分
- 每个 drift stage 的平均分

因为 WebShop 当前脚本里会跑：

- `correct_index = [3, 5, 2]`

所以应按三个 block 分析：

1. block 0: `correct_index = 3`
2. block 1: `correct_index = 5`
3. block 2: `correct_index = 2`

每个 block 默认 20 episodes。

### B. 适应效率指标

建议额外比较：

- 每个 drift block 中，第一次拿到 `1.0` 的 episode index
- drift 刚切换后的前 3 / 5 个 episodes 的平均分
- 从 drift 开始到恢复稳定高分所需的 episodes 数量

这组指标很重要，因为 Deferred Active Probing 的价值不只是最终分数，还包括：

- 它是否能在不依赖立即 replay 的情况下，仍然快速恢复。

### C. verifier 行为指标

建议额外从日志中提取：

- `pending states created`
- `pending states resolved`
- `deferred probe samples collected`
- `memory blocked visits`
- `deprecated experiences count`

这些指标可以帮助说明：

- 修改后的系统不是简单忘掉 memory；
- 而是在做有计划、有预算的 delayed verification。

---

## 12. 论文与 rebuttal 层面的表述建议

这次机制如果跑通，后续在 rebuttal / revision 中可以这样表述：

### 核心表述

> GLOVE does not require immediate replay of the exact same state-action pair.  
> When replay is infeasible, we defer verification by marking the suspicious state, suppressing stale memory at future revisits, and allocating probing budget to the suspicious action(s) over subsequent natural encounters.

### 中文理解

> GLOVE 不必依赖“立刻回放同一个 state-action 对”。当即时重放不可行时，系统会把该 state 标记为待验证状态，在未来自然重访时暂时屏蔽旧 memory，并把验证预算分配给可疑 action，从而在更长时间线上完成主动探测。

### 这个说法带来的好处

它把 reviewer 的质疑，从：

- “你这个方法只能在 controlled replayable environment 有说服力”

转成：

- “我们承认 immediate replay 是一种实现路径，但不是唯一前提；在 replay infeasible 时，GLOVE 仍可通过 deferred active probing 工作。”

---

## 13. 第一版实现的边界

为了让后续代码修改可控，第一版建议明确以下边界。

### 本次 v1 要解决的

- replay infeasible 时，不强制 immediate probe；
- 标记 pending state；
- future revisit 时屏蔽旧 memory；
- 有意识地把 `alpha` 分给 candidate actions；
- 达到 `alpha` 后更新 memory；
- 保持原命令不变；
- 跑 WebShop 做前后对比。

### 本次 v1 不强求解决的

- 永远不会再访问到的 state 怎么办；
- 高度模糊 state matching；
- 完全不可逆环境下如何保证 revisit；
- 理论部分如何重新严格证明；
- 对所有 env 一次性做完最优通用设计。

这次的目标是：

- 先把“reviewer concern 的工程性回应”做扎实；
- 再看是否扩展到其他 env。

---

## 14. 推荐的实现优先级

后续真正改代码时，建议按下面顺序推进。

### Step 1

在 verifier 中区分：

- replay confirmed invalid
- replay infeasible

### Step 2

新增 deferred probe store，并能标记 `pending state`

### Step 3

在 `execute_step()` 中实现：

- pending state 检测
- memory suppression
- probe budget routing

### Step 4

实现：

- sample accumulation
- `alpha` 触发更新
- stale memory realignment

### Step 5

增加日志与统计

### Step 6

用同一条 WebShop 命令重跑，对比新旧 `explorer_summary.csv`

---

## 15. 最终一句话定义

本次修改后的 GLOVE 可定义为：

> A replay-relaxed GLOVE variant that falls back to deferred active probing when immediate replay of a suspicious state-action context is infeasible, by marking the state, suppressing stale memory on future revisits, and allocating verification budget across subsequent natural encounters until memory can be realigned.

