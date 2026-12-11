# citric_mycel_acc 架构设计文档

## 1. 背景与设计目标

在深层通气柠檬酸发酵生产中，多座通气发酵塔并行执行玉米淀粉糖化液补料，在线仪表按不等间隔回传残糖浓度、通气比、搅拌功率、溶氧分压、发酵液 pH 与实测菌丝干重。工程上常出现三类典型难题：

1. **批切分漂移**：不同采集节点按单条、微批、整批或乱序分片进入模型训练时，传统浮点累加因结合律失效与大偏移量抵消，导致统计量与权重更新随切分方式漂移。
2. **脏槽位与异常工况混入**：定长采样帧包含空位/填充槽位与仪表缺失哨兵（如 `-999.0`）；染菌酸败或溶氧电极漂移会污染参数，而高糖补料高菌丝密度长尾批次则是高产工艺样本，不能一刀切剔除。
3. **跨配方代次与迟到罐次治理**：切换菌种或补料配方代次后若沿用旧优化器动量会造成参数污染；已落盘的迟到罐次若发现质检作废，需要可追溯撤回并回滚检查点。

本系统基于纯 Python 3.11 标准库实现，以 7 个单向无环子包分层隔离上述职责。

## 2. 子包拓扑与依赖边界

子包间严格遵循有向无环图（DAG），跨子包只允许通过 `__init__.py`、`contracts.py` 或 `service.py` 暴露的公开契约交互：

```
broth_capture
   ├──> sugar_rescale
   │       ├──> aerator_agg
   │       │       └──> biomass_step ──┐
   │       └──> spores_guard ──────────┼──> ferment_store ──> yield_reconcile
   └───────────────────────────────────┴─────────────────────────┘
```

- `broth_capture`：不依赖其他业务子包，负责原始记录解析、半开时间窗 `[start_ts, end_ts)` 过滤、空位/填充掩码标记、规范键 `(tank_id, harvest_ts, sample_seq)` 排序与微批切分。
- `sugar_rescale`：仅依赖 `broth_capture.contracts`，执行版本化特征缩放。缺失哨兵先被隔离到独立掩码，不参与均值和方差计算；遇到 `1e120` 或 `1e-120` 极端量级时按十进制指数阶进行公共幂次平移后再映射，杜绝浮点溢出或下溢；零方差特征自动回退为单位尺度零中心偏移并标记退化维度。
- `aerator_agg`：依赖 `broth_capture.contracts` 与 `sugar_rescale.contracts`。每个分片先按规范键确定性排序，再使用 `decimal.localcontext(prec=50)` 锚点平移二阶矩归约：先选定分片锚点向量，累计平移后的一阶加权偏移、二阶中心交叉矩阵及目标交叉项；分片合并时利用二阶矩平移恒等式统一对齐至规范锚点，从而在 `1e9 + delta` 大偏移量下仍满足结合律与交换律。
- `spores_guard`：依赖 `broth_capture.contracts` 与 `sugar_rescale.contracts`，加载 `config/aeration_limits.json` 规则集。区分三类裁决：超出物理上限或传感器硬故障直接拦截（权重归零）；染菌组合特征（低 pH + 低溶氧 + 残糖滞留）或溶氧探头异常尖峰施加降权；满足高糖补料且溶氧与搅拌功率匹配的高菌丝密度长尾样本保留其有效权重并标记 `TAIL_PRESERVED`。
- `biomass_step`：依赖 `sugar_rescale.contracts` 与 `aerator_agg.contracts`。实现配方代次锁定的加权岭回归微批梯度累积器。每次微批只累加有效掩码样本的加权梯度分子和有效权重分母，提交步进时按总有效权重精确归一化并叠加 L2 正则项与全局 L2 范数裁剪。一旦检测到 `formula_version` 变更，立即强制清零累积缓冲与动量向量并记录换版隔离事件。
- `ferment_store`：依赖 `biomass_step.contracts` 与 `spores_guard.contracts`。封装 SQLite WAL 存储（`journal_mode=WAL`、`synchronous=NORMAL`、`foreign_keys=ON`），提供配方版本注册、批次指纹幂等去重、带 `optimistic_rev` 的检查点乐观锁更新，以及分片账本记录与迟到罐次撤回回滚。
- `yield_reconcile`：依赖上游公开契约，完成批前/批后干重残差指标统计、五态切分等价对拍（单条、微批、合批、乱序、多塔分片）以及 `O(N)` 吞吐、P95 延迟与 `tracemalloc` 内存峰值基准。

## 3. 顶层编排与运行时接口

- `pipeline.py`：提供 `CitricAlignmentPipeline`，串联 7 个子包，支持完整批次对齐、规则热更新、分片撤回重算和故障场景回放。
- `http_api.py`：基于 `http.server.ThreadingHTTPServer` 的无依赖诊断服务，内置请求体大小上限、结构化错误码与线程锁保护。
- `cli.py`：提供 `demo`、`bench`、`fault-replay`、`serve` 四个子命令，统一输出 JSON 摘要以便脚本集成。

## 4. 第二阶段演进路线

当前版本提供完整的基线能力，预留了以下可平滑扩展的第二阶段演进方向：

1. **多阶段补料动态窗口自适应**：在 `broth_capture` 中引入按菌体对数生长期/产酸稳定期自动切换的分段窗口模板，支持跨班次交接重叠区间去重。
2. **多发酵车间异步检查点联邦合并**：基于 `aerator_agg` 的充分统计量分片格式，扩展 `ferment_store` 支持跨车间离线分片快照导入与冲突合并。
3. **原料玉米淀粉批次漂移校准**：在 `sugar_rescale` 与 `yield_reconcile` 之间增加季节性原料糖化率基线漂移监测，自动生成新版本缩放配方候选草案。
