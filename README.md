# IntentGate — 以意图为闸的电商智能客服 Agent

先判断用户想干什么，再决定走知识检索、走工具调用、走退款子流程还是转人工。
能查订单物流、答售后政策，也能把答不好的问题攒起来、经人工审核补回知识库，
还包含一个从语料、微调到 ONNX 推理服务全程落地的 17 类主题分类器。

## 能做什么

- **对话**：SSE 流式回复，附带结构化提取（意图、订单号、情绪等字段）
- **工具调用**：订单、物流、售后等内置 `@tool` 工具；物流与售后各有一台独立 MCP Server，运行时动态发现
- **知识问答（RAG）**：文档切块、`bge-m3` 嵌入、MySQL 与 Milvus 双写；BM25 + 向量混合检索、RRF 融合、重排、Query 改写；四策略对照评估与忠实度裁判
- **意图分流**：指代消解 → 意图识别（带置信度）→ 按意图路由；退款走独立子流程，支持 `interrupt / resume`
- **Agent**：LangGraph 工作流骨架 + ReAct 主力 Agent，上下文按滑窗、摘要、前缀缓存管理
- **可观测与数据飞轮**：Langfuse 自部署（数据不出本机）、按意图统计 token 成本；低置信度问题进问题池，经标准化查重与人工审核后写回知识库
- **主题分类器**：语料流水线 → `RoBERTa-wwm-ext` 多标签微调 → 验证集阈值扫描（全局阈值 + 逐类阈值）→ ONNX 导出与一致性校验 → 独立推理服务，旁路批量归类低置信度问题
- **后台页面**：聊天、知识库录入、RAG 评估、飞轮待审、观测与成本、主题分布、分类器验收

## 技术栈

FastAPI · LangGraph / LangChain · SQLAlchemy（async）· MySQL 8 · Milvus · MCP · Langfuse · PyTorch / Transformers / ONNX Runtime · uv · Docker Compose

聊天、嵌入、重排三组上游各自直连，没有网关这一层。模型名和地址都在 `.env` 里配
（`CHAT_*` / `EMBED_*` / `RERANK_*` 三组），换供应商、换模型不用改代码。

## 整体结构

```mermaid
flowchart LR
    U[用户] --> API[FastAPI · SSE]
    API --> G[LangGraph 主图]
    G --> R[指代消解]
    R --> I[意图识别 + 置信度闸]
    I -->|知识类| K[混合检索 + 重排]
    I -->|事务类| A[ReAct Agent]
    I -->|退款| S[退款子流程 interrupt / resume]
    A --> T[内置工具 + MCP Server]
    K --> KB[(知识库 MySQL + Milvus)]
    K --> ANS[依据证据作答]
    A --> ANS
    S --> ANS
    ANS --> U
    API -.低置信度问题.-> P[(问题池)]
    P --> CL[主题分类器 :8110]
    CL --> TP[主题分布 / 旁路归类]
    P --> F[飞轮：标准化查重 → 人工审核]
    F --> KB
    G -.回调观测.-> LF[Langfuse]
```

## 快速开始

前置：uv、Docker（含 compose）、make，以及一组可用的聊天 / 嵌入 / 重排模型密钥（默认配置按硅基流动填写）。

```bash
cp .env.example .env                  # 填 CHAT_* / EMBED_* / RERANK_* 三组密钥
docker compose up -d                  # MySQL + Milvus（含 etcd、MinIO），首次启动自动建表
make seed && make seed-conv           # 业务测试数据与历史会话
make kb-build && make kb-vectorize    # 知识库切块入库、向量化（调用上游嵌入接口）
make dev                              # 依赖容器 + MCP :8101/:8102 + 应用 :8000
```

浏览器打开 <http://localhost:8000> 就是聊天页，<http://localhost:8000/admin> 是后台入口。
`make dev` 是前台常驻进程，停止用 `make dev-down`。Windows 下它依赖 bash，请在 Git Bash 或 WSL 中执行。

详细的安装、配置和逐项验收步骤见 [DEPLOY.md](DEPLOY.md)。

## 代码怎么组织

| 位置 | 装的是什么 |
| - | - |
| `app/api/` | HTTP 入口。聊天、Agent、知识库录入、复核、验收页、成本看板 |
| `app/graph/` | LangGraph 那张图。`state` 状态、`nodes` 节点、`routing` 分流规则、`build` 组装 |
| `app/core/` | 单点能力。上游客户端、检索、重排、意图、指代、摘要、置信度、飞轮、可观测 |
| `app/kb/` | 知识怎么进库。切块、嵌入、双写 MySQL 与 Milvus、去重、从对话里挖问答对 |
| `app/tools/` | 工具系统。内置 `@tool`、MCP 客户端、注册表、统一执行引擎 |
| `app/db/` | 表模型与仓储 |
| `app/static/` | 前端页面。聊天、知识库录入、飞轮待审、观测与成本、主题分布、分类器验收 |
| `mcp_servers/` | 两台业务 MCP Server，物流和售后各一台，独立进程 |
| `sql/` | 建表与迁移脚本，MySQL 容器首次启动按文件名顺序自动执行 |
| `scripts/` | 建库、评估、微调等离线任务；`scripts/ch10/` 是主题分类器的完整流水线 |
| `tests/` | 单元测试，不调用真实模型 |
| `docs/superpowers/` | 各模块的设计 spec 与实施计划 |

## 各模块怎么验

`make test` 跑全部单测。下面这些要真实服务和上游在跑，前置条件见 `Makefile` 目标说明与各脚本开头的注释，`make help` 可列出全部目标。

| 模块 | 内容 | 验收命令 |
| - | - | - |
| 对话 | 流式对话、结构化提取 | `make eval` |
| 工具调用 | 内置业务工具，单轮 Function Calling | `make eval-agent` |
| 知识库 | 切块、嵌入、双写、对话挖知识 | `make kb-build` `make kb-vectorize` `make eval-retrieval` |
| 混合检索 | BM25 + 向量、RRF、重排、Query 改写、四策略评估 | `make smoke-rag` `make eval-rag` |
| 工作流与 Agent | LangGraph 骨架、ReAct 环 | `make eval-ch05` |
| 意图分流 | 分流器、指代消解、退款子流程 interrupt / resume | `make smoke-interrupt` `make eval-ch06` |
| 上下文管理 | 滑窗、摘要、前缀缓存 | `make eval-ch07` |
| 工具系统 | MCP 动态发现、统一执行引擎、审计日志 | `make eval-ch08` |
| 可观测与飞轮 | Langfuse 自部署、数据飞轮、成本账 | `make langfuse-up` `make flywheel` `make eval-flywheel` `make cost-report` |
| 主题分类器 | 语料、微调、评测、ONNX 导出 | `make ch10-corpus` `make ch10-train` `make ch10-eval` `make ch10-export` |

主题分类器在固定测试集（149 条）上 micro-F1 0.9455、macro-F1 0.941，17 个类目全部通过各自的容错红线；
导出的 ONNX 模型与 PyTorch 在全部测试样本上预测结果零不一致。评测明细、阈值扫描与错例复核可在 `/acceptance` 页面查看。

## 端口与页面

| 端口 | 是什么 |
| - | - |
| 8000 | 应用 |
| 8101 / 8102 | 业务 MCP Server，物流 / 售后 |
| 8110 | 主题分类器推理服务（`make classifier-up` 之后） |
| 3000 | Langfuse（`make langfuse-up` 之后） |
| 19530 | Milvus |

| 路径 | 页面 |
| - | - |
| `/` | 聊天 |
| `/admin` | 后台管理入口 |
| `/kb` | 知识库录入 |
| `/rag-eval` | RAG 评估 |
| `/review` | 飞轮待审队列 |
| `/observability` | 观测与成本 |
| `/topics` | 主题分布 |
| `/acceptance` | 分类器验收总览 |

## 许可证

MIT，见 [LICENSE](LICENSE)。
