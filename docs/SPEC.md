# citric_mycel_acc 数据契约与接口规范

## 1. 核心数据对象契约

### 1.1 补料取样记录（`BrothSample`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `tank_id` | `str` | 通气发酵塔编号，例如 `TANK-A01` |
| `harvest_ts` | `int` | 采样 Unix 秒级时间戳 |
| `sample_seq` | `int` | 同罐同秒递增序号 |
| `formula_version` | `str` | 补料配方与菌种代次标识，例如 `citric-f2026.1` |
| `residual_sugar_g_l` | `float \| None` | 残糖浓度 (g/L) |
| `aeration_vvm` | `float \| None` | 通气比 (vvm) |
| `agitation_kw_m3` | `float \| None` | 搅拌比功率 (kW/m³) |
| `dissolved_o2_pct` | `float \| None` | 溶氧分压百分比 (%) |
| `broth_ph` | `float \| None` | 发酵液 pH |
| `dry_biomass_g_l` | `float \| None` | 实测菌丝干重 (g/L) |
| `sample_weight` | `float` | 样本先验权重，默认 `1.0` |
| `is_padding` | `bool` | 是否为帧对齐空位/填充槽位 |

规范排序键定义为 `(tank_id, harvest_ts, sample_seq)`。生长期时间窗判定严格采用半开区间 `window_start <= harvest_ts < window_end`。

### 1.2 特征缩放配方（`ScalerRecipe`）

- 特征固定顺序：`["residual_sugar_g_l", "aeration_vvm", "agitation_kw_m3", "dissolved_o2_pct", "broth_ph"]`。
- 缺失哨兵集合默认包含 `{-999.0, -9999.0, -1e9}` 以及 `None` / `NaN` / `Inf`。
- 极端量级安全缩放：当特征绝对值超过 `1e18` 或非零幅度低于 `1e-18` 时，按公用 10 次幂指数进行预缩放再计算均值与标准差，保证平方项不触发浮点溢出或归零。
- 零方差保护：当某特征标准差小于 `1e-15` 时，记入 `degenerate_features`，映射值为 `0.0`。

### 1.3 通气塔充分统计量分片（`TowerMomentShard`）

每个分片采用高精度十进制字符串保存可精确结合的充分统计量：
- `shard_id`：分片唯一标识
- `formula_version`：配方代次
- `valid_count`：有效非空位样本计数
- `total_weight`：有效样本权重总和（高精度十进制字符串）
- `anchor_x` / `anchor_y`：特征与目标锚点向量
- `sum_dx` / `sum_dy`：相对于锚点的一阶加权偏移和
- `sum_dxx` / `sum_dxy` / `sum_dyy`：相对于锚点的二阶加权交叉矩阵与目标交叉项
- `canonical_digest`：规范键有序摘要哈希

### 1.4 守卫裁决（`GuardVerdict`）

- `PASS`：正常工况，保留原权重。
- `TAIL_PRESERVED`：高糖补料高菌丝密度长尾工况，保留不低于 `preserved_weight_floor` 的有效权重。
- `DOWNWEIGHTED`：疑似染菌尖峰或溶氧探头漂移，按 `downweight_factor` 降权。
- `REJECTED`：超物理边界、非有限目标值或硬性传感器故障，权重置 `0.0`。

## 2. 持久化存储规范（SQLite WAL）

数据库开启 `PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA foreign_keys=ON`，包含 4 张核心表：

1. `formula_versions`：配方代次元数据与激活时间。
2. `batch_receipts`：以 `batch_fingerprint` 为主键的幂等回执表，重复提交相同批次直接返回已有回执而不重复更新权重。
3. `checkpoint_snapshots`：保存权重向量、偏置、动量缓冲、步数、配方代次及单调递增的乐观锁版本号 `optimistic_rev`。写入时核验 `expected_rev`，冲突时拒绝覆盖并抛出冲突异常。
4. `shard_ledger`：记录每个分片的状态（`ACTIVE` / `RETRACTED`）、权重贡献与撤回原因，支持对迟到或作废罐次执行撤回与检查点回滚。

## 3. HTTP 接口契约

- `GET /healthz` -> `200 {"status": "ok", "formula_version": "...", "checkpoint_rev": N}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /citric/broth/align`
  - 请求体：`{"batch_id": "...", "formula_version": "...", "window_start": 0, "window_end": 172800, "microbatch_size": 8, "expected_rev": 0, "samples": [...]}`
  - 响应体：`200 {"receipt": {...}, "checkpoint": {...}, "guard_summary": {...}, "reconciliation": {...}}`（乐观锁冲突返回 `409`）
- `GET /citric/checkpoints` -> `200 {"checkpoints": [...], "active_shards": [...]}`
- `POST /citric/shards/retract`
  - 请求体：`{"shard_id": "...", "reason": "..."}`
  - 响应体：`200 {"retracted_shard_id": "...", "checkpoint": {...}, "remaining_active_shards": N}`
- `POST /citric/rules`
  - 请求体：包含 `rule_version` 及待更新的 `physical_bounds` / `contamination_triggers` / `high_sugar_tail_policy` 字段
  - 响应体：`200 {"rule_version": "...", "updated": true}`

## 4. 后续契约扩展预留

- `BrothSample` 预留可选扩展字典用于二期接入在线尾气 CO₂/O₂ 呼吸商特征。
- `TowerMomentShard` 序列化格式向后兼容，二期可直接通过跨节点 HTTP 同步接口进行多车间联邦聚合。
