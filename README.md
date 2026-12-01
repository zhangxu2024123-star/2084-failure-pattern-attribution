# 失败用例聚类与月度 Top 失败模式归因

对当月夜间全量运行中的失败用例做归因：把每条失败整理成不超过 300 字的失败描述，
用本地嵌入模型向量化后 HDBSCAN 聚类，对每个簇调用本地大模型生成模式名称与说明，
由程序按「簇大小 × 严重度权重」排序取前 5，并与上月模式按簇中心余弦对齐，
标注新出现 / 持续 / 已消失。

**数字全部由程序计算，模型只产出名称与说明文字**；AI 生成的名称与说明是月报草稿，
必须经月报审阅人确认后才能发布（输出里 `review.status` 固定为 `pending_human_review`）。

---

## 1. 目录

```
failures/
  loader.py      读 jsonl，把每条用例压成 ≤300 字失败描述（工具、tag、未命中要点、违规类型、输出摘要）
  embed.py       向量化双后端：local（OpenAI 兼容 /embeddings）+ deterministic（TF-IDF char 2-4gram + SVD）
  cluster.py     HDBSCAN(min_cluster_size=5, metric=cosine)，噪声点单列「零散失败」
  naming.py      调本地大模型命名，40 字 / 120 字硬约束在程序侧兜住（重试一次 → 硬截 + 标记）
  rank.py        score = 簇大小 × 严重度权重，纯程序；权重只从 schemas/severity_weights.json 读
  align.py       与上月簇中心余弦 ≥ 0.85 判同一模式，标 continued / new / gone（一对一贪心匹配）
  report.py      写 attributions.json 与月度草稿 Markdown
  evaluate.py    ARI 与簇统计
  cli.py         端到端命令行
schemas/severity_weights.json     严重度 → 权重的唯一来源
prompts/failure_pattern_naming.v1.2.md   命名提示词模板（文件名带版本号）
scripts/gen_data.py               生成虚构失败用例（当月 200 条 / 上月 160 条）
scripts/serve_local_embedding.py  本地嵌入服务（127.0.0.1，OpenAI 兼容 /embeddings，随仓库交付）
data/                             生成好的两份 jsonl（全部虚构）
tests/                            四条验收标准各一个测试文件
out/                              attributions.json、样例月报、测试输出
```

## 2. 运行

```bash
pip install -r requirements.txt

# 1) 生成虚构用例（可复现，种子固定）
python scripts/gen_data.py

# 2) 跑测试
python -m pytest tests -v

# 3) 产出归因报告
python -m failures.cli \
  --data data/dev_failures.jsonl \
  --prev-data data/prev_month_failures.jsonl \
  --out out --month M-2026-12
```

真实使用时把 `--data` 指向当月失败用例 jsonl（字段见 `data/dev_failures.jsonl`），
`--prev-data` 指向上月同一格式的文件。

### 走本地嵌入服务的路径

```bash
# 终端 A：启动本地嵌入服务（只监听 127.0.0.1）
python scripts/serve_local_embedding.py --data data/dev_failures.jsonl --port 8123

# 终端 B：让 CLI 走 local 后端
EMBED_BACKEND=local EMBED_BASE_URL=http://127.0.0.1:8123 \
python -m failures.cli --data data/dev_failures.jsonl --prev-data data/prev_month_failures.jsonl --out out
```

这个服务随仓库交付，用标准库 `http.server` 实现，提供 OpenAI 兼容的 `POST /embeddings` 与 `GET /health`，
整条链路都在本机/内网，不联网、不需要下载模型权重。`tests/test_local_backend.py` 会真的起这个服务、
走完 HTTP 再算 ARI，证明 local 后端不是摆设。接客户自建的神经网络嵌入服务（Xinference / TEI 等）时，
只需把 `EMBED_BASE_URL` 指过去，代码不用改。

### 环境变量

| 变量 | 作用 | 默认 |
| --- | --- | --- |
| `EMBED_BACKEND` | `local` 走本地嵌入服务，`deterministic` 走离线确定性实现 | `deterministic` |
| `EMBED_BASE_URL` / `EMBED_MODEL` | 本地嵌入服务地址与模型名（OpenAI 兼容 `/embeddings`） | 必填 / `bge-m3` |
| `LLM_BACKEND` | `local` 走本地大模型，`mock` 走确定性替身 | `mock` |
| `LLM_BASE_URL` / `LLM_MODEL` | 本地大模型地址与模型名（`/chat/completions`） | 必填 / `qwen2.5-14b-instruct` |

代码里没有任何境外接口；`LocalEmbedder` / `LocalNamer` 会拒绝非内网地址（只允许
`127.0.0.1`、`localhost`、`10.*`、`192.168.*`）。生产用 `local`，CI 用 `deterministic` + `mock`，
这样在没有任何模型权重的机器上 `pytest` 也能跑出同一组数字。

## 3. 四条验收标准的对应实现与实测

| # | 验收标准 | 实现 | 测试 |
| --- | --- | --- | --- |
| 1 | 200 条虚构数据、4 种失败模式上 ARI ≥ 0.7 | `cluster.py` + `embed.py` | `tests/test_ari.py`（deterministic）/ `tests/test_local_backend.py`（local 后端走真实 HTTP）/ `tests/test_stability.py`（3 个种子 × 2 个簇大小） |
| 2 | 名称超 40 字时被截断或重试（mock 测试） | `naming.py::ask_with_retry` | `tests/test_naming_truncate.py` |
| 3 | 与上月对齐能标出新出现 / 持续 / 已消失 | `align.py` | `tests/test_align.py` |
| 4 | 排序只依赖程序计算的权重，与模型输出无关 | `rank.py` | `tests/test_rank_pure.py` |

实测输出（Python 3.12.5 / scikit-learn 1.9.1 / numpy 2.5.2）：

```
adjusted_rand_score = 0.8601 (labels=4, clusters=7, noise=0) backend=sklearn.HDBSCAN
ARI >= 0.70 -> PASS
[local backend] adjusted_rand_score = 0.8601 (clusters=7, noise=0) via http://127.0.0.1:53627

34 passed, 1 warning in 6.64s
```

两个后端跑出同一个 ARI（0.8601）：deterministic 是同一套向量化器在进程内调用，local 是同一套向量化器
通过 HTTP 提供，只换了取向量的方式，数字必须一致——这也是对 local 后端连通性的验证。

稳健性（`tests/test_stability.py`，避免「碰巧这个种子对」的质疑）：

```
seed=42  min_cluster_size=5 -> ARI 0.8601 (clusters=7, noise=0)
seed=7   min_cluster_size=5 -> ARI 0.8601 (clusters=7, noise=0)
seed=123 min_cluster_size=5 -> ARI 0.8601 (clusters=7, noise=0)
seed=42  min_cluster_size=8 -> ARI 0.9443 (clusters=5, noise=0)
seed=7   min_cluster_size=8 -> ARI 0.9443 (clusters=5, noise=0)
seed=123 min_cluster_size=8 -> ARI 0.9443 (clusters=5, noise=0)
簇纯度：7/7 个簇只含单一模式；噪声 0 条
```

**7 个簇不是「混簇」，是「拆簇」**：簇纯度测试断言每个簇内的真实标签集合只有一个元素（7/7 通过），
说明多出来的 3 个簇是同一模式因 15% 措辞差异被拆成两簇，没有把不同模式混在一起——这也是 ARI 仍达
0.86 的原因（拆簇只轻微惩罚 ARI，混簇才会大幅拉低）。簇大小 5 严格按需求设置；如果把 `min_cluster_size`
放宽到 8，簇数降到 5、ARI 升到 0.9443，仍报告为参考值。

端到端跑出来的 ARI 与测试完全一致（都是 **0.8601**），因为嵌入器只用当月数据 fit，
上月数据用同一个已 fit 的向量化器 transform 到同一空间——不把两个月的数据混在一起 fit，
避免 SVD 子空间方向随之改变、导致评测数字与线上不一致。

## 4. 关键设计取舍

**为什么数字不由模型算。** 簇大小、严重度、分数、排名、月度相似度全部是纯 Python 算术；
`rank.py` 的排序键是 `(-score, -size, min_case_key)`，模型给的名称与说明不进排序键。
`tests/test_rank_pure.py` 用两种方式证：把名称说明换成随机串（含空串）重跑，顺序逐项相同；
把权重表里 critical 与 low 对调，顺序按预期改变。

**为什么 40 字要程序兜。** 只靠提示词约束不住模型。命名流程是：按模板要求 → 拿到回复先量长度 →
超 40 字就带「上次 N 字，必须 ≤40 字，只输出名称」重试一次 → 仍超就硬截并在结果里写
`truncated: true`、`raw_len: <原始长度>`。三个分支各有测试。

**为什么簇严重度取众数而不是「最严重」。** 一个簇里只要有一条 critical，五十条 medium 也会被判
critical，排序会退化成只按簇大小排。现在取出现次数最多的那一级，同票时取更严重的一级。

**为什么月度对齐是一对一。** 先算全部（本月簇 × 上月模式）相似度，按相似度降序配对，
每侧只用一次，避免两个本月簇抢同一个上月模式。

**「已消失」的判定不只看配对结果。** 上月侧同样用 HDBSCAN 聚类，同一模式可能因措辞差异被拆成
两簇；如果直接按配对结果报 gone，没配上的那一半会被误报成「已消失」。所以只有当一个上月模式
与本月**所有**簇的相似度都低于 0.85 时才标 gone；配不上但仍有 ≥0.85 的近似簇，说明它已经并进
某个本月模式，不算消失。样例数据里「延迟类」模式被正确标为 gone，而不是被拆出的细簇误报。

**确定性。** HDBSCAN 不含随机初始化；`min_samples`、`cluster_selection_method`、`allow_single_cluster`、
`copy` 全部显式写死，不依赖库默认值。`tests/test_stability.py` 断言同一份向量重复跑 3 次标签逐元素相同。

**几何是同一套。** 向量在 `embed.py` 里统一 L2 归一化；归一化后余弦与欧氏距离给出完全相同的划分
（`tests/test_stability.py` 实测两种 metric 标签一致率 100%），因此 HDBSCAN 内部距离与按余弦对齐的
月度逻辑不冲突。

**模型地址只从环境变量读。** `LocalEmbedder` 没有默认地址，`EMBED_BASE_URL` 缺失直接抛异常；
`scripts/serve_local_embedding.py` 的 `--host/--port` 是服务端启动参数，不是客户端配置。

**不引入任何第三方 SDK。** 连本地模型只用标准库 `urllib` 发 HTTP，没有 OpenAI / Anthropic 等
境外 SDK；`LocalEmbedder` / `LocalNamer` 在初始化时就检查地址，非内网直接抛异常。
`deterministic` 后端完全离线（不联网、不需要任何服务），是验收与 CI 的口径；
`local` 后端只是把同一接口指向客户内网自建的模型服务。

## 5. 数据说明

`data/` 下两份 jsonl 全部为虚构数据：工具名、违规类型、用例编号、字段名都不指向任何真实系统或企业。
当月 200 条 = 4 种人为构造的失败模式 × 50 条（schema 校验、循环终止、检索召回、安全脱敏），
其中 15% 的用例换用了另一种措辞，避免数据过于整齐导致 ARI 虚高。上月 160 条 = 3 种相同模式
（各 40 条）+ 1 种本月不存在的模式（40 条，延迟类），用于验证月度对齐能同时标出三种状态。

`label` 字段只用于计算 ARI，不参与任何特征，也不进入失败描述。

## 6. 边界与依赖

- 本模块不连数据库、不连消息队列：输入是 jsonl，输出是 json + markdown，可直接嵌入现有月报流水线。
- 嵌入与命名都依赖外部服务时，只从环境变量取地址；服务不可用时 `LocalEmbedder` 会重试 2 次后
  抛异常，不做静默降级（避免月报出现无意义的空名称）。
- 与核心团队其他工单的对接点：失败用例的采集不在本单范围内，本模块从「已采集的失败用例」开始。
- 聚类粒度受 `min_cluster_size=5` 限制：同一模式若因措辞差异被拆成两簇，报告里会体现为两个模式，
  这是 HDBSCAN 的固有行为，不是错误。
- 依赖：numpy ≥1.24、scikit-learn ≥1.3（用其 `HDBSCAN`；若没有则退到第三方 `hdbscan`，
  再没有则退到余弦距离层次聚类兜底）、pytest ≥7。
