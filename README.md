> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# citric_mycel_acc — 柠檬酸深层通气糖化液菌丝干重微批梯度累积与批不变计算引擎

面向深层通气柠檬酸发酵工艺的纯 Python 3.11 标准库建模与批不变检查点服务。输入糖化液补料罐次的残糖浓度、通气比、搅拌功率、溶氧分压、发酵液 pH 与菌丝干重采样记录，输出在单条、微批、合批、乱序与多通气塔不等长分片五种切分形态下严格一致的统计矩、加权岭回归梯度与可回滚检查点。

## 本机快速验证（零依赖直跑）

项目仅依赖 Python 3.11+ 标准库，无需安装任何第三方包或启动外部数据库即可在本机直接执行测试与命令行诊断：

```bash
# 运行全部单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 若环境已安装 pytest，也可直接运行
pytest -q

# 运行端到端示范流水线（含五态一致校验与检查点写入）
PYTHONPATH=src python3 -m citric_mycel_acc demo

# 运行 O(N) 吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m citric_mycel_acc bench --samples 600 --batch-size 12

# 运行故障回放（染菌异常拦截、配方换版隔离、迟到罐次撤回与冲突重放）
PYTHONPATH=src python3 -m citric_mycel_acc fault-replay

# 启动本地诊断 HTTP 服务（默认端口 8080，SQLite WAL 本地文件）
PYTHONPATH=src python3 -m citric_mycel_acc serve --host 127.0.0.1 --port 8080 --db ./ferment.sqlite3
```

## 核心子包与数据流

所有业务能力划分为 7 个物理隔离且呈有向无环依赖的子包，位于 `src/citric_mycel_acc/`：

- `broth_capture`：糖化液补料批次接入、生长期半开时间窗 `[start_ts, end_ts)` 裁剪、空位与填充槽位掩码屏蔽、规范键排序与微批切分。
- `sugar_rescale`：版本化特征缩放、缺失哨兵隔离、极端量级（`1e120` / `1e-120`）安全缩放与零方差特征保护。
- `aerator_agg`：多通气塔分片确定性归约，基于规范键排序与高精度十进制锚点平移二阶矩合并，抵御 `1e9 + delta` 大偏移量级抵消。
- `biomass_step`：配方代次锁定的菌丝干重收率加权岭回归微批梯度累积、换版状态清零隔离与 L2 范数梯度裁剪步进。
- `spores_guard`：离群染菌异常与溶氧探头漂移分片降权拦截、物理边界裁决，同时保留高糖补料高菌丝密度长尾工况。
- `ferment_store`：SQLite WAL 持久化检查点、配方版本表、批次幂等去重回执、乐观锁冲突检测与迟到罐次撤回回滚。
- `yield_reconcile`：批前/批后干重收率残差对账、五态等价对拍验证器与吞吐/P95/内存基准评估。

## HTTP 诊断接口

启动 `serve` 命令后暴露如下 JSON 接口：

- `GET /healthz`：健康检查与当前存储库状态。
- `GET /routes`：列出当前可用路由与请求方法。
- `POST /citric/broth/align`：提交补料批次样本，执行采集、守卫裁决、缩放、归约、梯度步进、持久化检查点与对账。
- `GET /citric/checkpoints`：查询已持久化的检查点快照、配方版本与乐观锁版本号。
- `POST /citric/shards/retract`：按分片标识撤回迟到或作废罐次，回滚有效账本并生成回滚检查点。
- `POST /citric/rules`：在线更新 `spores_guard` 物理边界与染菌/长尾策略规则。

更多架构设计细节与数据契约见 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## 可选容器化运行

如需在单容器环境中独立部署并对外映射至宿主机端口 `18553`，可使用仓库根目录下的单服务编排文件：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18553/healthz
```
