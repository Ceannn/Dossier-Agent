# Dossier Agent v0.1 MVP

Dossier Agent 是一个 evidence-governed memo agent。这个首个可运行切片严格遵守 [`docs/architecture.md`](/home/ceann/projects/python/Dossier-Agent/docs/architecture.md) 的产品边界，但在实现上做了两点收敛：工作流先用显式 Python 状态机而不是 LangGraph；source ingestion 只支持用户显式提供的 `text`、`url`、`pdf`，不扩展成开放式 web research。

当前切片覆盖：

- `POST /api/flagship/risk-dossier` 输入 ticker/公司名/CIK，自动拉 SEC facts、10-K risk、Google News RSS，生成带引用、冲突、低置信点、provider usage 的风险 dossier
- `POST /api/runs` 以 owner/reviewer 模式创建 run 并入队
- `GET /api/review-queue` 查看队列分桶
- `GET /api/review-queue/analytics` 查看队列吞吐、SLA 与 reviewer load
- `GET /api/review-queue/escalations` 查看需要升级处理的 run
- `POST /api/review-queue/notifications/send` 生成并记录 escalation notifications
- `GET /api/notifications` 查看 actor 的 notification log
- `POST /api/notifications/{id}/acknowledge` 确认通知
- `POST /api/ops/run-cycle` 执行一轮自动化 ops cycle
- `POST /api/ops/run-cycle/all` 执行一轮全团队 ops cycle
- `GET /api/ops/history` 查看 ops timeline / history
- `GET /api/ops/policy` 查看 SLA policy rules
- `GET /api/ops/policy/overrides` 查看 actor 级 policy overrides
- `POST /api/ops/policy/override` 写入 actor 级 policy override
- `GET /api/ops/anomalies` 查看持久化 anomaly log
- `POST /api/ops/anomalies/{id}/acknowledge` 确认 anomaly
- `POST /api/ops/anomalies/{id}/resolve` 记录 anomaly resolution note 并关闭
- `GET /api/portfolio/dashboard` 查看 portfolio 级完成率、冲突率、audit 覆盖率与 exemplar runs
- `GET /api/portfolio/scorecards` 查看 owner/reviewer 长期表现画像
- `GET /api/portfolio/exemplars` 查看最值得讲的 exemplar runs
- `GET /api/portfolio/health` 查看 provider health、audit gaps 与 portfolio 风险摘要
- `GET /api/portfolio/provider-benchmark` 比较不同 provider/profile 的稳定性与耗时
- `POST /api/portfolio/provider-benchmark/export` 导出 benchmark snapshot
- `GET /api/portfolio/provider-benchmark/history` 查看 benchmark snapshot 历史
- `GET /api/portfolio/provider-benchmark/compare/latest` 查看最近两版 benchmark diff
- `GET /api/portfolio/provider-benchmark/narrative/latest` 查看 benchmark narrative summary
- `POST /api/portfolio/digests/generate` 生成 portfolio digest
- `GET /api/portfolio/digests` 查看 digest 历史
- `GET /api/portfolio/digests/compare/latest` 查看最近两版 digest diff
- `GET /api/portfolio/trends/export` 导出 digest trend markdown/csv
- `GET /api/ops/anomalies/latest` 查看最近一轮对比识别出的异常
- `GET /api/ops/reports/weekly` 生成 weekly ops report
- `POST /api/ops/reports/weekly/export` 导出 weekly ops report artifact
- `GET /api/ops/reports/weekly/history` 查看 weekly ops report 历史
- `GET /api/runs` 查看 run 列表
- `GET /api/runs/{id}` 查看状态
- `GET /api/runs/{id}/state` 查看完整 workflow state
- `GET /api/runs/{id}/timeline` 查看 run audit timeline
- `GET /api/runs/{id}/lifecycle-summary` 查看单 run 生命周期摘要
- `GET /api/runs/{id}/diagnostics/summary` 查看单 run 的 provider health 摘要
- `GET /api/runs/{id}/flight-recorder` 查看 Agent Flight Recorder：每步 input/output hash、fallback、provider call、citation 和 replay fingerprint
- `GET /api/runs/{id}/confidence-budget` 查看 Confidence Budget：source/citation/conflict/support/execution/policy 分项得分与 publish gate
- `GET /api/runs/{id}/context-compression` 查看 Context Compression Report：raw/source/chunk/evidence/prompt 字符压缩率与 citation coverage
- `GET /api/runs/{id}/privacy-guard` 查看 Privacy Guard：email、phone、SSN、token/API key 等敏感信息风险
- `POST /api/runs/{id}/multi-agent-review` 运行 bounded Multi-Agent Review Mode：bull/bear/audit 只基于 approved evidence 做压力测试
- `POST /api/runs/{id}/multi-agent-debate` 运行 Evidence-Bound Bull/Bear/Audit Debate：两轮多空审查、引用审计、Judge verdict 和修复计划
- `GET /api/runs/{id}/multi-agent-debate` 查看 debate rounds、claim verdicts、revision plan 和 trace artifact
- `GET /api/runs/{id}/evidence-firewall` 查看 Evidence Firewall：prompt injection、stale source、低可信来源和 HTML 噪声检查
- `GET /api/runs/{id}/replay-harness` 查看 Replay Harness：state-level replay fingerprint 与 hash consistency 检查
- `GET /api/runs/{id}/memo-integrity-gate` 查看 Memo Integrity Gate：citation/conflict/support/policy/confidence/firewall/multi-agent 总门禁
- `GET /api/runs/{id}/agent-contracts` 查看 Agent Contract Harness 对单 run 的 typed contract / invariant 检查
- `GET /api/runs/{id}/financial-facts` 查看 Financial Fact Kernel 抽取的 metric/basis/period/value 和金融一致性问题
- `GET /api/runs/{id}/claim-verification` 查看 Claim-Level Verifier：逐条 memo claim 映射 evidence、support score 和 financial issue
- `GET /api/runs/{id}/eval-dashboard` 查看 Eval Dashboard：unsupported claims、citation coverage、conflicts、privacy、cost、latency、cache hit 和 replay fingerprint
- `POST /api/failure-injection/demo` 运行 Failure Injection Harness，模拟 provider failure、phantom citation、compound degradation
- `POST /api/red-team-harness/run` 运行 Red Team Harness adversarial scenarios
- `POST /api/agent-contract-harness/run` 运行 Agent Contract Harness synthetic scenarios
- `POST /api/queue/reclaim-stale` 手动运行 Queue Lease Reclaimer，恢复超时 running job
- `GET /api/runs/{id}/provider-usage` 查看单 run provider call、cache hit、token 和 estimated cost 汇总
- `GET /api/portfolio/provider-usage` 查看 portfolio provider usage 聚合
- `GET /api/provider-cache/stats` 查看 provider cache backend 与命中统计
- `GET /api/provider-replay/stats` 查看 Persistent Provider Replay 记录与命中统计
- `POST /api/data-sources/preview` 预览行业数据源 adapter 输出，不创建 run
- `GET /api/tools/registry` 查看 Tool Registry 中 SEC/BLS/World Bank/openFDA/news 等 research tools
- `POST /api/tools/preview` 直接预览某个 research tool 输出
- `GET /api/runs/{id}/diagnostics` 查看 LLM trace / fallback diagnostics
- `GET /api/runs/{id}/retrieval-report` 查看 hybrid retrieval / RAG 召回报告
- `GET /api/runs/{id}/graph-trace` 查看 agent graph-shaped execution trace
- `GET /api/runs/{id}/memory-suggestions` 查看 institutional memory suggestions
- `GET /api/runs/{id}/evidence-graph` 查看 source/chunk/extraction/evidence/conflict/section/citation 图
- `GET /api/runs/{id}/evidence-gaps` 查看证据缺口分析
- `GET /api/runs/{id}/policy-checks` 查看 policy-as-code guardrail 结果
- `GET /api/runs/{id}/support-matrix` 查看 claim support matrix / uncertainty scoring
- `GET /api/runs/{id}/review` 查看 review payload
- `POST /api/runs/{id}/submit-owner-review` 提交 owner review
- `POST /api/runs/{id}/reviewer-decision` 提交 reviewer decision
- `POST /api/runs/{id}/eval/alignment` 运行可选的 P1 claim-evidence alignment eval
- `POST /api/runs/{id}/eval/reliability` 运行 source reliability eval
- `POST /api/runs/{id}/eval/temporal` 运行 temporal consistency eval
- `POST /api/runs/{id}/eval/support-matrix` 运行 claim support matrix eval
- `POST /api/evals/gold/regression` 运行 fake-mode gold regression
- `POST /api/evals/prompt-suite` 运行 prompt quality eval suite
- `GET /api/evals/prompt-suite/history` 查看 prompt eval 历史
- `POST /api/interview/demo-bundle/export` 导出面试 demo bundle
- `GET /api/interview/demo-bundle/history` 查看 demo bundle 历史
- `POST /api/interview/packet` 导出面试 packet：elevator pitch、talk track、架构亮点、demo commands、acceptance checks 和已知限制
- `GET /api/runs/{id}/sections` 查看 section-level drafts
- `POST /api/runs/{id}/sections/{section_id}/regenerate` 重生成单个 section
- `GET /api/runs/{id}/compare/latest` 对比当前 artifact 与上一个 artifact 版本
- `GET /api/runs/{id}/evals` 查看已保存的 eval 结果
- `POST /api/runs/{id}/resume` 提交 review decision 并入队恢复执行
- `GET /api/runs/{id}/export` 导出 Markdown artifact
- EvidenceItem 一等公民建模
- 简单但真实的 conflict detection
- review gate 状态持久化
- review payload 内含 source cards、evidence lineage、conflict cards
- owner/reviewer 双角色 review desk 与 audit timeline
- priority / deadline 驱动的 review queue 与 workflow analytics
- portfolio dashboard 与 exemplar runs 面试展示层
- provider diagnostics summary 与 portfolio health 摘要
- escalation queue 与 provider benchmark
- hybrid retrieval / RAG recall layer，不把 RAG 当最终答案层
- graph-shaped execution trace，不强制迁移 LangGraph
- institutional memory suggestions，只作为 review 参考
- evidence graph，把 source、chunk、evidence、conflict、section、citation 建成可审计关系图
- evidence gap analysis，显式指出 subquestion/section/source 层面的证据缺口
- policy-as-code guardrails，用结构化 policy checks 表达安全和质量硬门
- prompt quality eval suite，量化 prompt contract 表现
- claim support matrix，把 memo claim 映射到 evidence/source/uncertainty
- Research Planner，把 ticker/company 任务拆成 business risk、financial health、legal/regulatory、macro、recent news、data gaps 六类 subquestion
- Tool Registry，把 SEC companyfacts、10-K risk、Google News RSS、BLS、World Bank、openFDA 暴露成可预览 research tools
- Gap Detector / Repair Loop，对 critical/warning evidence gap 触发一轮官方来源优先的补检索
- Claim-Level Verifier，在最终 memo 之后逐条 claim 绑定 citation/evidence，并叠加 Financial Fact Kernel 问题
- Eval Dashboard，把 unsupported claims、citation coverage、conflicts、privacy、prompt injection、provider usage、latency、cache hit、replay fingerprint 汇总成单页指标
- interview demo bundle，一键沉淀面试展示材料
- 只用 approved evidence 生成 memo
- section-level regeneration 与 artifact compare
- 自动 citation integrity checks

## 架构简化

- 仍然保留 `EvidenceItem`、`ConflictPair`、`ReviewDecision`、`MemoArtifact` 等核心对象。
- 不做 LangGraph interrupt/checkpoint，改为把完整 `RunState` 存进 PostgreSQL 的 `runs.state_json`。
- 不做 open web research；source ingestion 只读取用户显式提供的 text、url、pdf。
- 主 workflow 不强依赖外部 vector database；当前 retrieval 默认是本地 hybrid scorer。项目内置可选 SQLite Vector Store，生产建议替换为 pgvector。
- `MemoOutline` 先走确定性生成，避免为首切片引入额外 prompt 链。

## 省钱模式

- 默认 `DOSSIER_LLM_MODE=fake`，应用启动后不会调用任何外部模型。
- 这意味着日常开发、接口联调、重复测试和绝大多数本地演示都不消耗 API 额度。
- 只有你显式把 `DOSSIER_LLM_MODE` 改成非 `fake` 时，后端才会使用你配置的 OpenAI-compatible provider。
- 默认 `DOSSIER_RETRIEVAL_MODE=fake`，hybrid retrieval 不调用外部 embedding API。
- `/healthz` 会返回当前 `llm_mode`，方便确认现在是不是省钱模式。

Flagship eval demo：

```bash
python scripts/run_eval_dashboard_demo.py
python scripts/run_eval_dashboard_demo.py --json
```

这个脚本会跑完整 fake-mode workflow，输出 Research Planner、Tool Registry/Repair Loop、Claim-Level Verifier 和 Eval Dashboard 结果，适合面试时快速展示“不是一次性 RAG，而是可评测 agent runtime”。

真实公司 benchmark：

```bash
python scripts/run_real_company_benchmark.py \
  --tickers AAPL TSLA NVDA BA PFE JPM INTC UNH \
  --provider fake \
  --json-out reports/real_company_benchmark.json \
  --md-out reports/real_company_benchmark.md
```

`--provider fake` 会拉真实 SEC/news 官方数据，但用本地 deterministic LLM 跑 workflow，适合稳定测 ingestion、evidence governance、claim verification 和 citation gate。`--provider real` 会使用 OpenAI-compatible provider，并输出 provider calls、tokens、cache hit 和 estimated cost。

本地 Vector Store：

```bash
python scripts/run_vector_db_demo.py --json-out /tmp/dossier_vector_demo.json
```

它用 SQLite 存向量、确定性 hash embedding 做可复现检索，支持 metadata filter、tenant isolation、stale vector detection、delete/privacy 和 citation lineage。API 包括：

- `POST /api/vector-store/upsert`
- `POST /api/vector-store/query`
- `POST /api/vector-store/delete`
- `POST /api/vector-store/stale`
- `GET /api/vector-store/stats`

生产环境建议把同一接口换成 pgvector，并保留 tenant/source metadata filter 与删除语义。

## 目录

```text
dossier_agent/
  api.py
  workflow.py
  models.py
  repository.py
  services/
sql/schema.sql
demo/conflicting_company_texts.json
gold_set/
scripts/init_db.py
scripts/run_worker.py
scripts/demo_local.py
scripts/run_gold_regression.py
scripts/run_provider_benchmark.py
scripts/run_portfolio_digest.py
scripts/run_prompt_eval.py
scripts/run_ops_loop.py
scripts/smoke_real_provider.py
frontend/app.py
```

## 环境要求

- `conda` 环境：`ml`
- Python: `3.11+`，当前已验证 `ml` 环境是 `3.12`
- PostgreSQL: 需要显式 TCP 连接串，例如 `postgresql://postgres:postgres@localhost:5432/dossier_agent`
- 一个支持 OpenAI-compatible API 的 key

## 安装

先激活你指定的环境：

```bash
conda activate ml
```

安装项目依赖：

```bash
python -m pip install -e ".[dev]"
```

复制环境变量模板并填写：

```bash
cp .env.example .env
```

最少需要设置：

```bash
DATABASE_URL=postgresql://dossier_agent:123456@localhost:5432/dossier_agent
DOSSIER_LLM_MODE=fake
OPENAI_API_KEY=your_compatible_key_here
OPENAI_BASE_URL=https://your-provider.example.com/v1
OPENAI_MODEL=your-provider-model
OPENAI_TIMEOUT_SECONDS=20
OPENAI_MAX_RETRIES=1
OPENAI_RETRY_BACKOFF_SECONDS=0.75
DOSSIER_PROVIDER_PROFILE=balanced
OPENAI_PROVIDER_REPLAY_MODE=record
OPENAI_PROVIDER_REPLAY_PATH=.dossier/provider_replay.sqlite3
DOSSIER_QUEUE_LEASE_TIMEOUT_SECONDS=900
DOSSIER_QUEUE_MAX_ATTEMPTS=3
```

开发和测试时建议保留：

```bash
DOSSIER_LLM_MODE=fake
```

只有在你要跑真实模型 demo 时，再切到：

```bash
DOSSIER_LLM_MODE=openai-compatible
```

如果你就是直接用 OpenAI，`OPENAI_BASE_URL` 可以留空；如果你用兼容 OpenAI 协议的第三方服务，保留环境变量名 `OPENAI_API_KEY` 即可，它只是代码里的统一命名，不要求这一定是 OpenAI 官方签发的 key。

`OPENAI_PROVIDER_REPLAY_MODE=record` 会按 request hash 持久化 provider response，不保存 raw prompt；需要事故复盘或确定性回放时切到 `replay`，系统会按 request hash 回放历史 response，miss 时直接失败而不是打真实 provider。

## 初始化数据库

先确保目标数据库存在，例如：

```bash
createdb -h localhost -p 5432 -U postgres dossier_agent
```

然后初始化 schema：

```bash
python scripts/init_db.py
```

## 启动后端、Worker 与前端

```bash
uvicorn dossier_agent.api:app --host 127.0.0.1 --port 8000 --reload
```

另起一个终端启动 worker：

```bash
python scripts/run_worker.py
```

另起一个终端启动 Streamlit 前端：

```bash
streamlit run frontend/app.py
```

健康检查：

```bash
curl http://127.0.0.1:8000/healthz
```

如果返回里看到 `"llm_mode":"fake"`，说明当前不会消耗外部 API。

前端默认连接 `http://127.0.0.1:8000/api`，提供四个主要操作面：

- `Launch`: 创建新 run
- `Queue`: 查看 `Needs My Action / Needs My Review / Returned / Completed` 分桶，以及 overdue / due soon / bottleneck analytics
- `Queue`: 查看 escalation list，明确该催 owner、reviewer 还是系统
- `Queue`: 可以直接 dispatch escalation notifications，并查看 notification log
- `Portfolio`: 查看 completion rate、eval coverage、citation clean rate、provider benchmark 与 exemplar runs
- `Portfolio`: 可以直接生成 digest、导出 benchmark snapshot，并查看历史
- `Portfolio`: 可以直接运行一次 ops cycle，模拟自动化运营
- `Portfolio`: 可以运行全团队 ops cycle，并查看 ops timeline
- `Portfolio`: 可以直接看 latest anomalies 和 digest diff
- `Portfolio`: 可以查看 SLA policy，并确认 anomaly
- `Portfolio`: 可以直接看 trend export、benchmark diff 和 weekly ops report
- `Portfolio`: 可以直接看 actor scorecards、benchmark narrative 和 weekly report history
- `Portfolio`: 可以写入 policy override，并为 anomaly 记录 resolution note
- `Portfolio`: 查看 provider/audit health、portfolio risk summary 与 exemplar runs
- `Review`: 按 owner/reviewer 身份审阅并提交
- `Memo`: 查看导出 memo、浏览 sections、触发 section regeneration
- `Quality`: 查看 lifecycle summary，触发 eval，查看历史 eval 结果、artifact compare 与 audit timeline

## 本地 Demo

Demo 数据在 [`demo/conflicting_company_texts.json`](/home/ceann/projects/python/Dossier-Agent/demo/conflicting_company_texts.json)。它包含一组刻意设计的冲突：

- 管理层说 `revenue grew 15% in 2024`
- 分析师说 `revenue remained essentially flat in 2024`

运行端到端 demo：

```bash
python scripts/demo_local.py
```

这个 demo 依赖 API 和 worker 都已经启动；API 只负责入队，真正的执行由 worker 消费 `run_jobs` 完成。

如果你要跑真实模型版 demo，先把 `.env` 里的 `DOSSIER_LLM_MODE` 改成非 `fake`，再重启后端。

当前 ingestion 支持：

- `text`: 直接粘贴文本
- `url`: `http(s)://...` 或本地 `file://...` URL
- `pdf`: 本地 `.pdf` 文件路径

对 `url`，系统只抓你显式提供的地址；不会继续扩展搜索。对 `pdf`，系统会按页提取文本，再切成段落进入 evidence 流程。

这个脚本会：

1. 调 `POST /api/runs` 创建 run
2. 等 worker 把 run 推进到 `awaiting_review`
3. 拉取完整 state，打印 evidence 数量与 conflict 数量
4. 对第一组 conflict 自动提交 `keep_a`
5. 调 `POST /api/runs/{id}/resume` 继续执行
6. 等 worker 完成生成
7. 调 `GET /api/runs/{id}/export` 打印最终 Markdown memo 和 citation check 摘要

## API 速览

创建 run：

```bash
curl -X POST http://127.0.0.1:8000/api/runs \
  -H "X-Dossier-Actor: owner-1" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Should we invest in Company X based on its 2024 performance?",
    "reviewer_id": "reviewer-1",
    "priority": "urgent",
    "due_at": "2026-04-20T18:00:00+08:00",
    "sources": [...]
  }'
```

查看 review queue：

```bash
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/review-queue
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/review-queue/analytics
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/review-queue/escalations
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/review-queue/notifications/send
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/notifications
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/run-cycle
curl -X POST http://127.0.0.1:8000/api/ops/run-cycle/all
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/history
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/policy
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/policy/overrides
curl -X POST -H "X-Dossier-Actor: owner-1" -H "Content-Type: application/json" \
  -d '{"priority":"urgent","owner_wait_hours":2,"reviewer_wait_hours":3,"overdue_critical_hours":1}' \
  http://127.0.0.1:8000/api/ops/policy/override
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/anomalies
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/anomalies/<ANOMALY_ID>/acknowledge
curl -X POST -H "X-Dossier-Actor: owner-1" -H "Content-Type: application/json" \
  -d '{"resolution_note":"Raised threshold temporarily during provider migration."}' \
  http://127.0.0.1:8000/api/ops/anomalies/<ANOMALY_ID>/resolve
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/dashboard
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/scorecards
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/exemplars
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/health
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/provider-benchmark
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/provider-benchmark/export
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/provider-benchmark/history
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/provider-benchmark/compare/latest
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/provider-benchmark/narrative/latest
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/digests/generate
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/digests
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/digests/compare/latest
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/portfolio/trends/export
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/reports/weekly
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/reports/weekly/export
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/reports/weekly/history
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/ops/anomalies/latest
```

查看完整 state：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/state
```

查看 diagnostics：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/diagnostics
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/diagnostics/summary
```

跑一个本地 provider benchmark：

```bash
python scripts/run_provider_benchmark.py --provider fake --iterations 1
```

如果要对当前真实 provider 的不同 profile 做对比：

```bash
python scripts/run_provider_benchmark.py --provider current --profiles balanced fast --iterations 1
```

通过 API 生成一份 portfolio digest：

```bash
python scripts/run_portfolio_digest.py --actor owner-1
```

跑一个本地 ops automation cycle：

```bash
python scripts/run_ops_loop.py --once
```

持续轮询：

```bash
python scripts/run_ops_loop.py --interval-seconds 300
```

查看 review payload：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/review
```

查看 audit timeline：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/timeline
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/lifecycle-summary
```

owner 提交 review：

```bash
curl -X POST http://127.0.0.1:8000/api/runs/<RUN_ID>/submit-owner-review \
  -H "X-Dossier-Actor: owner-1" \
  -H "Content-Type: application/json" \
  -d '{
    "actions": [
      {
        "action_type": "resolve_conflict",
        "target_id": "CP1",
        "detail": {
          "resolution": "keep_a",
          "user_rationale": "Prefer the issuer-reported metric for this decision."
        }
      }
    ],
    "submission_note": "Owner submits the first pass for reviewer approval."
  }'
```

reviewer 批准或退回：

```bash
curl -X POST http://127.0.0.1:8000/api/runs/<RUN_ID>/reviewer-decision \
  -H "X-Dossier-Actor: reviewer-1" \
  -H "Content-Type: application/json" \
  -d '{
    "approved": true,
    "decision_note": "Approved for generation."
  }'
```

轮询状态时会返回 `generation_progress`，包含当前 phase、当前章节和已完成章节数。

导出 Markdown：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/export
```

运行 alignment eval：

```bash
curl -X POST http://127.0.0.1:8000/api/runs/<RUN_ID>/eval/alignment
```

运行 source reliability eval：

```bash
curl -X POST http://127.0.0.1:8000/api/runs/<RUN_ID>/eval/reliability
```

运行 temporal consistency eval：

```bash
curl -X POST http://127.0.0.1:8000/api/runs/<RUN_ID>/eval/temporal
```

运行 gold regression：

```bash
curl -X POST http://127.0.0.1:8000/api/evals/gold/regression
```

查看 retrieval / graph / memory 技术层：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/retrieval-report
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/graph-trace
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/memory-suggestions
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/evidence-graph
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/evidence-gaps
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/policy-checks
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/support-matrix
```

运行 prompt quality eval 并导出面试 demo bundle：

```bash
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/evals/prompt-suite
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/evals/prompt-suite/history
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/runs/<RUN_ID>/eval/support-matrix
curl -X POST -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/interview/demo-bundle/export
curl -H "X-Dossier-Actor: owner-1" http://127.0.0.1:8000/api/interview/demo-bundle/history
```

查看 section drafts：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/sections
```

重生成单个 section：

```bash
curl -X POST http://127.0.0.1:8000/api/runs/<RUN_ID>/sections/SEC2/regenerate
```

对比最近两版 artifact：

```bash
curl http://127.0.0.1:8000/api/runs/<RUN_ID>/compare/latest
```

## 测试

测试使用内存仓储和 fake LLM，不依赖 PostgreSQL 或 OpenAI：

```bash
pytest
```

跑 gold regression 脚本：

```bash
python scripts/run_gold_regression.py
```

跑 prompt quality eval 脚本：

```bash
python scripts/run_prompt_eval.py --actor owner-1
```

## RAG Optimization and Ablation

这条链路把 Dossier Agent 扩展为可评测的 Agent/RAG runtime：query intent routing、typed DAG execution、schema-validated tool calls、structure-aware chunking、finance-aware hybrid retrieval、rule-based reranker、claim verification、provider replay、ablation report 和 hyper-search 都能本地运行。

Demo 命令：

```bash
python scripts/run_rag_ablation.py --dataset data/eval/finance_rag_eval.yaml
python scripts/run_hypersearch.py --dataset data/eval/finance_rag_eval.yaml
```

脚本会生成：

- `reports/ablation_report.md`
- `reports/eval_dashboard.json`
- `reports/hypersearch_results.csv`

Hyper-search 会覆盖 `chunk_size`、`overlap`、`dense_top_k`、`bm25_top_k`、`rerank_top_k`、`hybrid_alpha`、`source_trust_weight`、`freshness_weight`、`ticker_match_weight` 和 `period_match_weight`。当前脚本会写出 1536 组参数 trial。

当前由脚本生成的 ablation 表：

| Retrieval Config | Recall@5 | Recall@10 | MRR | Citation Coverage | Unsupported Claims | Financial Mismatch | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 0.922 | 0.985 | 0.950 | 0.992 | 0 | 0 | 821.5 |
| Dense only | 0.900 | 0.985 | 0.928 | 0.992 | 0 | 0 | 65.9 |
| Hybrid | 0.930 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.6 |
| Hybrid + Rerank | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.3 |
| Hybrid + Rerank + Parent-Child | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 68.2 |
| Hybrid + Rerank + Repair Loop | 0.970 | 0.985 | 0.983 | 0.992 | 0 | 0 | 70.2 |

面试话术：

> 我不是只做了一个金融 RAG demo，而是做了一个可评测的 Agent/RAG runtime。它有 query intent routing、typed DAG execution、schema-validated tool calls、structure-aware chunking、finance-aware hybrid retrieval、rule-based reranker、claim verification、provider replay、ablation report 和 hyper-search。每个模块的收益可以用 Recall@K、MRR、Citation Coverage、Unsupported Claim Count、Financial Mismatch、Latency 和 Cost 量化。

## Multi-Agent Review Layer

新增的 multi-agent layer 是受约束的结构化审查层，不是自由聊天。Supervisor 根据 Semantic Router 和 DAG Planner 分配 `financial_data_agent`、`risk_factor_agent`、`news_agent`、`audit_agent`；Creator-Critic review 会从 approved evidence 生成/抽取 claims，再由 bull、bear、audit reviewer 输出 Pydantic critique，aggregator 汇总成 claim-level verdict，revision planner 决定重写、补证据、降置信度或阻断发布。

API：

```bash
POST /api/runs/<RUN_ID>/supervisor-dispatch
POST /api/runs/<RUN_ID>/multi-agent-review
GET /api/runs/<RUN_ID>/multi-agent-review
```

CLI demo：

```bash
python scripts/run_multi_agent_review.py --query "Analyze Tesla 2023 cash flow and regulatory risks" --ticker TSLA
python scripts/run_multi_agent_review.py --run-id <RUN_ID>
```

Trace artifacts：

- `runs/<RUN_ID>/messages.jsonl`
- `runs/<RUN_ID>/agents/<agent_name>.json`
- `runs/<RUN_ID>/multi_agent_review.json`

## Evidence-Bound Multi-Agent Debate

这个模块接在 Generator / Claim Extraction 之后、Memo Integrity Gate 之前。它不是自由聊天式 multi-agent，而是一个受 evidence contract 约束的两轮 debate：

```text
Draft Memo
-> Claim Extraction
-> Bull Reviewer
-> Bear Reviewer
-> Audit Reviewer
-> Round 2 Rebuttal
-> Judge Aggregator
-> Revision Planner
-> Memo Integrity Gate
```

运行 demo：

```bash
python scripts/run_multi_agent_debate.py --run-id demo_multi_agent_debate
```

API：

```bash
POST /api/runs/<RUN_ID>/multi-agent-debate
GET /api/runs/<RUN_ID>/multi-agent-debate
```

Example output：

```json
{
  "claim_id": "claim_002",
  "bull": "weakly_supported",
  "bear": "weakly_supported: overclaim",
  "audit": "supported citation but weak evidence",
  "final_verdict": "weakly_supported",
  "repair_action": "rewrite_section"
}
```

Why this is not roleplay：

- All reviewers are evidence-bound.
- They can only cite approved `evidence_ids`.
- They return typed JSON / Pydantic schemas.
- Judge Aggregator applies deterministic claim-level rules.
- Revision Planner maps verdicts to rewrite, request-more-evidence, downgrade-confidence, remove-claim, or block-publish actions.

Demo trace：

- `runs/<RUN_ID>/multi_agent_debate.json`

跑真实 provider smoke：

```bash
DOSSIER_LLM_MODE=openai-compatible python scripts/smoke_real_provider.py
```

## 首切片之外仍未做的内容

- LangGraph interrupt/resume 与 checkpoint
- PDF export
- 更完整的 P2 gold set
- outline 编辑
- production-grade pgvector index / embedding provider
