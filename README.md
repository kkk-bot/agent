# Synthetic Population Agent

## 许可证与非商业使用

本项目原创代码采用 [PolyForm Noncommercial License 1.0.0](LICENSE)。允许在许可证规定的非商业范围内使用、学习、修改和分发；商业用途不在本许可证授权范围内，如需商用，须另行取得权利人的书面许可。分发时须保留许可证和必要声明。完整条款以 LICENSE 为准。

本项目属于源代码公开、限制商业使用的软件，不是 OSI 定义的开源软件。第三方依赖、数据集、模型及其他第三方材料仍适用各自的许可证；本项目的许可证不改变这些材料的授权条件。数据来源与署名见相关数据清单及文档。

这是一个基于 FastAPI、Ollama 和 LangGraph 的本地合成人群研究工具。输入目标人群和产品概念后，可以访谈虚拟消费者，了解他们可能在意什么，以及什么条件下会考虑试用或购买。根据访谈调整产品说明、价格或推广文案后，可以在同一批合成样本上比较新旧方案，演练从看到介绍到考虑购买的过程。

## 在「产品研究」工作区开始

1. 打开「产品研究」，写下目标人群和研究任务。可让系统根据任务开始，也可指定「先访谈再生成 Agent 版本」「试跑一个方案」或「比较方案或人群」。比较时可用一组人测试两个方案，也可用多组人测试同一个方案。单方案试跑可在「高级设置」选择行为旅程或连续模拟。需要编辑结构化场景时，点「编辑完整场景」。[打开产品研究](http://127.0.0.1:8011/#workspace=research-agent)
2. 点「开始研究」。系统会核对文字描述中的人群，并在卡片上显示匹配结果。核对后点「用这组人」，或输入「年龄改成 35–44 岁」重新筛选。已有明确目标人群时，也可以在开始前展开「选择已保存人群」，或在「人群」页点「用这组人开始研究」。
3. 核对方案预览卡片。访谈路径可以查看回答、继续追问或编辑 Agent 版本的文案。改完先点「更新预览」，再点「确认并运行」。Study 使用确认时的方案版本、人群和参数执行。
4. 在结果卡片查看结果并下载 HTML 报告。保存当前会话地址，刷新后会回到同一个研究。任务中断时，可在该会话中点「恢复执行」。

「添加产品资料（可选）」可导入本地 UTF-8 `.txt` 或 `.md`。Agent 按关键词从本次选中的资料中查找片段。预览、结果和 HTML 报告可回查来源版本与行号。若在预览里更换资料，点「更新资料并生成预览」后核对新版。确认时会冻结本次引用。默认原版与 Agent 版本共享商品事实，显式测试售价或规格时可在预览中指定变化。[RAG 开发方案与 QA](docs/research-rag-development.md)

LangGraph 管理研究分支、暂停确认和会话恢复，检查点保存在本机。启动前运行 `.venv/bin/python -m pip install -r requirements.txt` 安装依赖，然后执行 `scripts/server_8011.sh start`。访谈使用顶部选定的 Ollama 模型，例如已安装的 `qwen3:4b-instruct`。选用已有方案并采用规则模拟时，模拟阶段无需调用模型。

旧「场景与模拟」地址会打开「试跑一个方案」。旧研究 Agent 会话地址、历史 Study 和 HTML 报告地址继续可用。「研究设计」可用于直接管理版本化 Study。

需要联网查公开竞品时，可在启动服务的环境配置 `BRAVE_SEARCH_API_KEY`，然后重启服务。研究表单会显示「联网搜索词（可选）」，只向搜索服务发送你在该字段填写的关键词。留空时继续本地研究。网页摘要、链接及日期会单独显示在结果和报告里。 [Brave Search Web API](https://api-dashboard.search.brave.com/api-reference/web/search/get)

开发阶段、验收条件和 QA 记录见 [研究 Agent 开发计划](docs/research-agent-development.md)。

## 使用示例：上架前测试一款收纳架

1. 输入「帮我研究广州市天河区 25–34 岁的人下单前会担心什么。产品介绍：售价 99 元的免打孔收纳架。」确认卡片里的地区、年龄和匹配数。
2. 看虚拟访谈记录。如果多次出现承重或墙面顾虑，可以追问「还需要看到什么信息才会考虑下单？」，再根据已核实的产品规格改写说明。
3. 更新预览后运行比较。原版和 Agent 版本使用相同的人群及模拟设置。报告可用于决定真人访谈要追问什么，以及小规模投放优先测试哪版文案。

## 人群数据与证据

系统从公开人口普查数据建立 `population_cells`，据此生成带权重和标签的 `synthetic_agents`。
这些统计数据用于构建合成人群结构。虚拟消费者的回答和方案指标是合成探索结果，反映模型在给定场景下的判断。

关键字段和输出按来源标记为 `observed`、`public_aggregate`、`derived`、`imputed`、`rule`、`llm` 或 `simulated`。
基准模型只使用已登记来源、提交为校准候选并经审核明确接纳的真实观测数据进行更新。

## 功能

### Stage 16.3：独立 HTML 研究报告

在“研究设计”选择已有 Study，点击 `HTML Report（下载报告 / 打印 PDF）`。
也可调用 `GET /studies/{study_id}/report.html` 下载单文件报告。文件内嵌样式、无脚本、
无外部资源；下载后可独立阅读，浏览器打印时选择“另存为 PDF”（A4 横向）。

报告包含研究问题、冻结人群和方案、比较矩阵、证据行链接、逐方案建议及限制。
默认只读取当前研究版本的最新运行；新修订尚未运行时明确显示未知，不借用旧结果。
失败和零基准沿用 16.2 的未知语义。购买阻力与可选因素仅标为研究输入，
不冒充模型归因；没有归因数据时不生成主要阻力排名。所有报告继续标注“合成探索结果”，
关联观测数据不自动升级结论。导出不调用模型、不修改历史研究或数据库结构。

### Stage 16.2：人群 × 产品方案比较

研究设计现在在进入工作区时自动更新人群与方案选项，保留已填写表单和勾选。
也可使用“刷新”更新选项，不再重新载入已保存研究覆盖草稿。
选择方案后，通过 `Baseline scenario（基准方案）` 指定基准；确认后锁定，
更换基准需要新修订。旧研究继续使用其冻结的首个方案，不改写历史结果。

研究设计中的最新运行增加逐格比较表，API `GET /study-runs/{id}` 和 Study JSON
导出同步包含 `comparison`（`study_comparison_v1`）。复用冻结的 Study cells，
不改写历史快照，也无需数据库迁移。

- 每个 Study 比较一个选定结果阶段；可选择认知、考虑、试用、采纳、购买、续费、
  留存或流失，不把这些不同口径混成一个指标。
- 首个冻结场景版本作为基准，只比较相同人群、执行模式和模型的方案。
  绝对差值显示为百分点；相对变化为 `(方案概率-基准概率)/基准概率`，零基准显示未知。
- 任一重复失败、缺失或概率无效时，完整格子的结果与差值保持未知。
  `available_repeat_mean` 仅是有效重复的诊断均值，不替代完整结果。
- 有效重复数量和比例用于执行覆盖；人群权重来自冻结定义，完整结果的覆盖权重
  表示该格对应的合成人群权重，不是实测受访人数。重复和重叠人群均不得直接加总。
- 所有格子标为“合成探索结果”；关联观测数据不自动提升证据状态。
- 手机尺寸下左右滑动比较表。独立客户报告仍属于后续 Stage 16.3。

### Stage 16.1：通用消费产品描述

场景解析后的结构化编辑器支持七种消费产品类型、产品名称、价值主张、使用场景、
购买阻力、替代方案和风险。价格方式继续使用原有 `pricing`，目标行为使用
`target_behavior`，避免建立两套计费或目标字段。

新增可选 `consumer_product` 扩展（`version: consumer_product_v1`），外层仍是
`scenario_definition_v2`。旧定义不会自动补入扩展；保存修改会创建新版本，历史
Scenario 和 Study 快照不改写，无数据库迁移。

规则解析可使用明确标签，例如：
`产品类型：实体商品；产品名称：收纳架；价值主张：减少整理时间；售后：一年保修。`
自然语言未能确定的内容可在编辑器补充，不按品类猜测。

- 数据授权、配送、安全、耐用性、售后、学习成本、质量、便利性可分别设为
  未知、已声明、不适用；已声明必须填写说明。
- 认知、考虑、试用、采纳、购买、续费、留存、流失可分别设置行为适用性。
  未知不等于不适用；明确不适用的目标禁止保存，Study 预览/确认也会检查所选结果。
- 新增因素目前仅用于结构化描述及传递，不新增 Rule 评分系数，也不会替代下方
  原有价格、权限等模拟字段。通用行为结果矩阵与报告属于后续 Stage 16.2/16.3，
  本步不宣称新增行为已具备独立预测模型。

- 提供 `POST /chat` 接口
- 提供 `GET /` 网页聊天界面
- 提供 `GET /health` 健康检查接口
- 提供 `GET /ollama/models` 已安装模型列表接口
- 请求格式：`{"message": "..."}`
- 返回格式：`{"reply": "...", "sources": [...]}`
- 调用本地 Ollama API：`http://localhost:11434/api/chat`
- 顶部模型选择器会动态读取本机 Ollama 已安装模型；默认使用 `qwen2.5:3b`
- 当前模型会应用到场景解析、AI Agent 模拟、多人群对比、虚拟人运行和系统助手
- 使用 SQLite 人口数据库：`database/population.db`
- 支持导入公开 census CSV，生成 `population_cells`
- 支持从 population cells 生成 weighted synthetic agents
- 支持 agent 标签倒排索引：`agent_tags`
- 支持 cohort builder：按地区、年龄、性别、城乡、教育、收入和 traits 阈值筛选目标人群
- 支持 Structured Scenario Builder：规则或本地 Ollama 解析、结构化复核、草稿/确认和不可变版本历史
- 支持 Validation & Evaluation Harness：导入真实结果并分别评估 Rule、LLM、Hybrid
- 使用简单 RAG：先从 `indexes/doc_chunks.json` 检索最相关的资料片段，再把 top 3 片段发送给模型
- 每次成功回答后，把用户问题和 AI 回答保存到 `logs/conversations.jsonl`
- 提供 `POST /feedback` 接口，用来保存修正后的正确答案

## 系统结构

```text
公开 census CSV
↓
scripts/import_census.py
↓
database/population.db
↓
population_cells
↓
scripts/generate_agents.py
↓
synthetic_agents + agent_tags
↓
FastAPI /chat
↓
Ollama 组织自然语言回答
```

当前 MVP 的数据库表：

- `population_cells`：真实公开人口统计 cell，例如某省、市、区县、年份、城乡、人口、年龄结构、性别比。
- `synthetic_agents`：从 population cells 拆出来的带权重 agent，包含年龄组、性别、教育、收入、城乡、traits、标签和来源。
- `agent_tags`：倒排标签索引，用于以后快速筛选人群。
- `trait_sources`：记录每个 latent trait 的来源类型、输入字段、可信度和说明。
- `trait_source_catalog`：记录调查数据候选源、样本、年份、地区、许可和采用状态。
- `trait_measurements`：保存从公开统计频数推导出的 trait 测量锚点与标准化方法。
- `trait_calibration_models`：保存可版本化的 source-backed trait 校准增量。
- `population_base_versions`：保存人口统计口径、层级选择规则和 Agent 权重平衡方法。
- `region_adjustments`：记录省份级 traits 调节因子。
- `city_tier_adjustments`：记录城市等级 traits 调节因子。
- `cohorts`：保存一次筛选后的目标人群。
- `simulation_runs`：保存一次场景模拟结果。
- `scenarios`：保存场景名称、草稿/确认/归档状态和当前版本指针。
- `scenario_versions`：保存不可变 `ScenarioDefinitionV2`、原始文本、解析器和模型来源。
- `reports`：保存 simulation 生成的 Markdown 报告。
- `calibration_feedback`：保存真实反馈，用来记录预测误差和后续校准建议。
- `calibration_versions`：把 cohort 历史反馈转换成有界 traits、scenario 和行为参数校准层。
- `schema_migrations`：记录数据库结构迁移版本和阶段信息。
- `evaluation_datasets`：记录评估数据集来源、许可、是否为演示数据和质量摘要。
- `evaluation_cases`：保存冻结的人群、场景、真实采用率、样本量、分区和版本快照。
- `evaluation_predictions`：保存每个 case 对应的 Rule、LLM、Hybrid 冻结预测。
- `evaluation_runs`：保存指标、细分误差、验证状态和可复现配置。

核心 API：

- `GET /population/summary`：查看人口底盘规模。
- `GET /cohorts/options`：获取筛选器可用选项。
- `POST /cohorts/query`：按条件筛选目标人群。
- `POST /cohorts/save`：保存一次筛选结果，形成可复用 cohort。
- `GET /cohorts`：查看已保存 cohorts。
- `POST /simulations/run`：对已保存 cohort 运行场景模拟。
- `POST /simulations/run-agents`：用同一冻结场景运行本地 LLM 虚拟人并计算 Hybrid 结果。
- `GET /simulations`：查看最近的模拟记录。
- `POST /scenarios/parse`：用规则及可选本地 Ollama 把原始文本解析为结构化场景。
- `POST /scenarios`、`PUT /scenarios/{id}`：新建场景或生成新的不可变版本。
- `GET /scenarios`、`GET /scenarios/{id}`：查看场景列表和完整版本历史。
- `POST /scenarios/{id}/clone`、`DELETE /scenarios/{id}`：复制或软归档场景。
- `POST /reports/generate`：根据 simulation 生成 Markdown 报告。
- `GET /reports`：查看最近报告。
- `GET /reports/{report_id}`：查看单份报告。
- `POST /calibration/feedback`：提交真实采用率、观察标签和备注，生成预测误差与校准建议。
- `GET /calibration/feedback`：查看最近真实反馈记录，可按 simulation 或 cohort 过滤。
- `GET /calibration/model`：查看某个 cohort 当前最新的校准版本。
- `GET /evaluation-datasets/template.csv`：下载评估数据 CSV 模板。
- `POST /evaluation-datasets/import`：严格校验并导入 CSV/JSON 评估数据。
- `GET /evaluation-datasets`：查看已导入数据集及质量状态。
- `GET /evaluation-datasets/{dataset_id}`：查看冻结 case、预测和版本快照。
- `POST /evaluations/run`：运行 Rule、LLM、Hybrid 指标和细分误差评估。
- `GET /evaluations`：查看评估历史，可按 dataset 过滤。
- `GET /evaluations/{evaluation_run_id}`：查看单次评估结果和可复现信息。
- `POST /agent/run`：自然语言 agent 编排，一句话完成 cohort、simulation 和 report。
- `GET /traits/sources`：查看 traits 的来源、输入字段和可信度。
- `GET /traits/calibration`：查看当前校准版本、测量锚点、数据源许可、Agent 覆盖率和待校准 traits。
- `GET /regions/adjustments`：查看地区调节规则。
- `GET /cities/adjustments`：查看城市等级调节规则。
- `GET /agents/{agent_id}`：查看基础 Agent 或已运行 Persona 的完整详情；可用 `simulation_id` 锁定模拟上下文。
- `POST /chat`：聊天接口，会结合 RAG 和人口数据库上下文。

## 1. 安装依赖

建议先创建虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 2. 启动 Ollama

请确认 Ollama 正在运行，并且已经下载模型：

```bash
ollama list
```

如果 Ollama 没有启动，可以运行：

```bash
ollama serve
```

## 3. 启动 FastAPI 项目

如果你新增或修改过 `docs/` 里的资料，先构建 RAG 索引：

```bash
python scripts/build_index.py
```

如果你还没有建立人口数据库，先导入 census 数据并生成 synthetic agents：

```bash
python scripts/import_census.py --download
python scripts/generate_agents.py
```

如果 CSV 已经在 `data/` 文件夹里，可以直接运行：

```bash
python scripts/import_census.py
python scripts/generate_agents.py
```

然后启动项目。需要让 8011 服务在 Codex 任务或终端结束后继续运行时，使用项目自带的
后台服务脚本：

```bash
scripts/server_8011.sh start
scripts/server_8011.sh status
```

脚本通过 macOS detached `screen` 会话托管 Uvicorn，默认连接当前
`database/population-stage13.db`，并将运行日志写入
`logs/uvicorn-8011.log`。服务不会再随 Codex 执行会话或显示器熄屏退出。常用管理命令：

```bash
scripts/server_8011.sh restart
scripts/server_8011.sh logs
scripts/server_8011.sh stop
```

开发分支需要使用其他隔离数据库时，可以在启动前明确覆盖：

```bash
SYNTHETIC_POPULATION_DB=database/population-stage12.db \
  scripts/server_8011.sh start
```

直接执行 `.venv/bin/python -m uvicorn main:app --reload` 仍适合临时前台调试，
但该进程会随当前终端或 Codex 执行会话结束，不应作为长期预览服务。未设置数据库变量
且不使用服务脚本时，应用仍使用 `database/population.db`。该 detached 会话不会跨
macOS 注销或重启；重新登录或开机后再次运行 `scripts/server_8011.sh start` 即可。

如果 Homebrew 更新 Python 后 `.venv/bin/python --version` 报路径不存在，可在项目目录中
原地更新虚拟环境链接与元数据（不会下载模型）：

```bash
ln -sfn "$(command -v python3.14)" .venv/bin/python3.14
python3.14 -m venv --upgrade .venv
.venv/bin/python -c "import fastapi, httpx, uvicorn; print('venv ok')"
```

### 本地模型基准

在“数据与模型”工作区的 `Local Model Benchmark（本地模型基准）` 中：

1. 选择 2–3 个已安装 Ollama 模型。
2. 选择 1–3 个已激活虚拟人。
3. 设置统一问题、统一场景和 1–3 次重复。
4. 点击 `Run Benchmark（运行基准）`，等待后台任务完成。

结果会分别展示结构成功率、决策一致性、traits 依据、记忆隔离、
重复稳定性、Persona 差异度和延迟。该基准用于选择本地模型，不代表
真实市场预测准确率；预测准确率必须使用带真实结果的 Model Evaluation。

启动后，API 地址是：

```text
http://127.0.0.1:8000
```

## 4. 打开网页聊天界面

浏览器打开：

```text
http://127.0.0.1:8000
```

页面标题是 `My Local AI Agent`。

使用方式：

1. 在输入框里输入问题
2. 点击 `Send`
3. 页面会显示 AI 的 `reply`
4. 页面会显示本次回答用到的 `sources`
5. 如果回答不够好，可以在 feedback 输入框填写正确答案
6. 点击 `Save Feedback` 保存修正答案

页面里的 `sources` 是 RAG 检索出的资料来源。它可以帮你检查模型是否参考了正确资料：

- `source_file` 表示来源文件
- `chunk_id` 表示来源片段编号
- `preview` 表示片段开头的一小段内容

如果你问的是 report，sources 里应该出现和 report 相关的资料片段。如果 sources 是空的，说明这次没有检索到相关资料。

### 在网页上提交 feedback

每次 AI 回复下方都有一个 feedback 区域。

如果 AI 回答不够好：

1. 在 `Enter corrected answer here...` 输入框里写入正确答案
2. 点击 `Save Feedback`
3. 保存成功后，页面会显示 `Feedback saved successfully.`

如果没有填写正确答案就点击保存，页面会提示：

```text
Please enter a corrected answer before saving.
```

网页端 feedback 会调用同一个 `/feedback` 接口，保存位置仍然是：

```text
train_data/corrections.jsonl
```

这些修正记录以后可以通过 `scripts/convert_to_sft.py` 转换成 SFT 数据，用于后续微调实验。当前项目只保存和转换数据，不会真正开始训练模型。

## 5. 使用 /health 健康检查

`/health` 用来快速检查本地 AI Agent 项目的运行状态，方便 debug。

浏览器打开：

```text
http://127.0.0.1:8000/health
```

也可以用 curl：

```bash
curl http://127.0.0.1:8000/health
```

返回示例：

```json
{
  "status": "ok",
  "checks": {
    "app": "ok",
    "ollama": "ok",
    "model": "ok",
    "docs_folder": "ok",
    "index_file": "ok",
    "population_database": "ok",
    "logs_folder": "ok",
    "train_data_folder": "ok"
  }
}
```

每个 check 的含义：

- `app`：FastAPI 应用是否正在运行
- `ollama`：是否可以连接到本地 Ollama
- `model`：Ollama 中是否存在 `qwen2.5:3b`
- `docs_folder`：`docs/` 文件夹是否存在
- `index_file`：`indexes/doc_chunks.json` 是否存在
- `population_database`：`database/population.db` 是否存在
- `logs_folder`：`logs/` 文件夹是否存在
- `train_data_folder`：`train_data/` 文件夹是否存在

如果 `ollama` 是 failed，请先确认 Ollama 已启动：

```bash
ollama serve
```

也可以检查模型是否存在：

```bash
ollama list
```

如果 `model` 是 failed，请确认已经下载：

```bash
ollama pull qwen2.5:3b
```

如果 `index_file` 是 failed，请重新构建知识库索引：

```bash
python scripts/build_index.py
```

如果 `population_database` 是 warning，请建立人口数据库：

```bash
python scripts/import_census.py --download
python scripts/generate_agents.py
```

如果有任何检查失败，`status` 会变成 `warning`，但 `/health` 接口不会崩溃。

## 6. 使用 /chat API

可以用 curl 测试：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"广东省2020年人口和 synthetic agents 情况"}'
```

成功时会返回类似：

```json
{
  "reply": "...",
  "sources": [
    {
      "chunk_id": "chunk-1",
      "source_file": "assignment.txt",
      "preview": "Software Engineering Assignment Notes..."
    }
  ]
}
```

如果问题包含人口、普查、城市、区县、人群、权重、agent 等关键词，系统会先查询
`database/population.db`，再把数据库结果交给 Ollama 组织回答。

也可以直接查看人口底盘摘要：

```bash
curl http://127.0.0.1:8000/population/summary
```

返回示例：

```json
{
  "population_cells": 7432,
  "synthetic_agents": 124709,
  "total_agent_weight": 2137671792.15,
  "years": [2010, 2020]
}
```

## 7. 人口数据库与 synthetic agents

### 导入公开 census 数据

默认使用 GitHub 仓库 `leiii/census` 的公开 CSV：

```bash
python scripts/import_census.py --download
```

这会下载并导入：

```text
data/census_city_2010-2020_v1.csv
data/census_county_2010-2020_v1.csv
```

导入后会创建：

```text
database/population.db
```

### 生成 weighted synthetic agents

```bash
python scripts/generate_agents.py
```

默认生成规则：

- 年份：`2020`
- 版本：`v2_source_calibrated`
- 最小权重：`5000`
- 城市层使用 `urban/rural` cell
- 区县层使用 `total` cell
- 年龄段：`0-14`、`15-17`、`18-24`、`25-34`、`35-44`、`45-59`、`60-64`、`65+`
- 每个 agent 带有基础 traits：`risk_aversion`、`price_sensitivity`、`privacy_concern`、`innovation_adoption`、`trust_need`、`social_influence`
- 每个 agent 带有 `trait_confidence` 和 `lineage`，用于说明 traits 的可信度与数据来源

可以调整参数：

```bash
python scripts/generate_agents.py --year 2020 --min-weight 10000
```

`innovation_adoption`、`privacy_concern` 和 `trust_need` 现已使用 WVS China 2018
公开分类频数构造的全国代理锚点进行保守校准。它们仍不是直接的产品行为测量。
`price_sensitivity`、`risk_aversion` 和 `social_influence` 暂时仍是规则估计。
细年龄段也是规则拆分的 MVP 版本：`15-17` 到 `45-59` 来自 census 的 `15-59` 大组，`60-64` 和 `65+` 来自 `60+` 与 `65+` 指标拆分。

### 数据来源与可信度

当前系统把字段分成两类：

```text
真实公开数据：
population
male_female_ratio
age_0_14_pct
age_15_59_pct
age_60_pct
age_65_pct
province / city / county

来源校准代理数据：
innovation_adoption
privacy_concern
trust_need

规则估计数据：
细年龄段
education_level
income_band
price_sensitivity / risk_aversion / social_influence
```

每个 trait 都有来源说明：

```text
risk_aversion        age_group + income_band
price_sensitivity    income_band + urban_rural
privacy_concern      education_level + gender
innovation_adoption  age_group + education_level + urban_rural
trust_need           age_group
social_influence     urban_rural + education_level
```

可以查看 trait 来源：

```bash
curl http://127.0.0.1:8010/traits/sources
curl http://127.0.0.1:8010/traits/calibration
```

迁移已有 Agent 到当前校准版本：

```bash
.venv/bin/python scripts/calibrate_traits.py --year 2020
```

脚本是幂等的；同一校准版本不会重复叠加。系统只存储公开汇总频数和派生锚点，
不捆绑 WVS respondent microdata。受非商业或研究用途限制的 CFPS/GPS 数据源只登记为
候选来源，不进入当前面向甲方的校准结果。

### 人口统计口径与权重

系统不会把城市层和区县层直接相加。每次 Cohort 根据查询范围选择一个 canonical
population universe：

```text
全国 / 省级 Any           -> county total
全国 / 省级 urban/rural   -> city urban 或 city rural
城市 Any                  -> city urban + rural；缺少完整拆分时回退 city total
区县                      -> county total
直辖市                    -> 使用同名 province/city，并遵循城市或区县规则
```

生成 Agent 时，每个 population cell 至少保留 12 个代表 Agent。通过阈值保留的
Agent 权重会重新归一，使该 cell 的 Agent 权重之和精确等于 census population。
缺失区县年龄结构时依次使用父级城市、全省城市加权或全国城市加权 profile，并在
Agent lineage 中记录来源。

重建当前人口底盘：

```bash
.venv/bin/python scripts/rebuild_population_base.py --year 2020 --min-weight 5000
```

Cohort API 和报告中的 `population_basis` 会显示人口底盘版本、统计层级、参考人口、
canonical source population、Agent universe weight、地理覆盖率、生成覆盖率、筛选占比和警告。
当前全国 2020 区县明细覆盖城市 total census 参考人口的约 98.30%；Agent 权重对已经
纳入的 2,670 个区县 cell 覆盖 100%。

### 调节因子层

系统现在加入了两层地区调节：

```text
省份级 region adjustment
城市等级 city-tier adjustment
```

它会让相同年龄、性别、城乡、教育和收入的人群，在不同省份、不同城市等级下拥有不同的 traits。

示例：

```text
广东省：
innovation_adoption +0.04
price_sensitivity -0.03
privacy_concern +0.02
social_influence +0.03

福建省：
innovation_adoption +0.02
price_sensitivity -0.01
privacy_concern +0.01
social_influence +0.015

河南省：
innovation_adoption -0.02
price_sensitivity +0.035
privacy_concern -0.005
social_influence -0.01
```

城市等级示例：

```text
tier_1:
innovation_adoption +0.035
price_sensitivity -0.025
privacy_concern +0.02
social_influence +0.025

new_tier_1:
innovation_adoption +0.025
price_sensitivity -0.015
privacy_concern +0.015
social_influence +0.02

provincial_capital:
innovation_adoption +0.015
price_sensitivity -0.005
privacy_concern +0.01
social_influence +0.01
```

这样 Province 和 City 不再只影响代表人口数量，也会影响：

```text
average_traits
acceptance_score
risk_flags
```

可以查看地区调节规则：

```bash
curl http://127.0.0.1:8000/regions/adjustments
curl http://127.0.0.1:8000/cities/adjustments
```

当前覆盖：

```text
省级地区：33 个
城市等级规则：38 个城市
```

注意：当前调节因子仍然是 MVP 规则估计，不是外部真实消费、收入或数字化指数校准结果。后续应接入城市等级、收入、教育、互联网渗透率等真实公开数据来替换或校准。

## 8. Cohort Builder

网页首页已经包含一个简单的 cohort builder，可以按下面这些条件筛选目标人群：

```text
province
city
county
region_level
age_group
gender
urban_rural
education_level
income_band
min_weight
privacy_concern minimum / maximum
innovation_adoption minimum / maximum
price_sensitivity minimum / maximum
```

三个 trait 支持 `Any`、`Low`、`Typical`、`High` 和 `Custom range`。快捷区间使用
当前 2020 synthetic Agent 池的加权分位数：

```text
Low       <= P25
Typical   P25 to P75
High      >= P75
```

Minimum 和 Maximum 都只接受闭区间 `[0, 1]` 内的数值，`0` 和 `1` 本身有效。
输入框可以留空，表示该方向不设限制；小于 `0` 或大于 `1` 的值会被网页立即拒绝，
API 也会返回 `422`，不会将越界条件写入查询。

网页会同时显示 P25、中位数、P75、来源和 trait confidence。它们是当前 Agent 池
的相对筛选标准，不是经过真实问卷验证的行业阈值。

也可以直接调用 API：

```bash
curl -X POST http://127.0.0.1:8000/cohorts/query \
  -H "Content-Type: application/json" \
  -d '{
    "country": "China",
    "year": 2020,
    "province": "广东省",
    "gender": "female",
    "age_group": "18-24",
    "urban_rural": "urban",
    "income_band": "high",
    "traits": {
      "innovation_adoption": {"gte": 0.607},
      "price_sensitivity": {"lte": 0.573}
    },
    "limit": 5
  }'
```

返回内容包括：

```text
matched_agents
total_weight
average_traits
confidence_summary
trait_sources
distributions
top_tags
sample_agents
```

筛选后可以在网页上点击 `Save Cohort Only` 仅保存当前结果；同一页面状态下重复点击会复用已保存的 Cohort ID。

## 9. Scenario Simulation

保存 cohort 后，可以输入一个场景并点击 `Run Simulation`。第一版模拟使用
`v1_trait_rules` 规则模型，根据 cohort 的平均 traits 和场景文本估计：

```text
acceptance_score
adoption_probability
estimated_adopters
estimated_resistant
risk_flags
key_drivers
explanation_tree
```

Scenario parser 会解析价格金额：

```text
免费 / 0 元       price_intensity = 0.0
1-19 元/月       price_intensity = 0.2
20-49 元/月      price_intensity = 0.45
50-99 元/月      price_intensity = 0.7
100 元以上/月    price_intensity = 0.9
```

例如：

```text
月费 10 元  → low price pressure
月费 29 元  → medium price pressure
月费 99 元  → high price pressure
月费 199 元 → very high price pressure
```

促销场景会把首期激励和长期价格压力分开。例如：

```text
首月 9.9 元，之后每月 29 元
-> introductory_price_amount = 9.9
-> regular_monthly_price = 29.0
-> effective_first_year_monthly_price = 27.41
-> price_intensity = 0.45（按长期 29 元计算）
```

当前可识别免费试用、首期价、折扣、优惠券、立减、返现、赠送周期、退款保障、
年付优惠和限时优惠。金融场景还会提取产品类型、预期收益声明、借款利率、通胀、
市场风险、流动性约束、杠杆、本金保障和监管保障。收益率等数字只作为场景声明，
不会被当成实时行情或保证收益。

也可以直接调用 API：

```bash
curl -X POST http://127.0.0.1:8000/simulations/run \
  -H "Content-Type: application/json" \
  -d '{
    "cohort_id": "cohort_xxx",
    "scenario": "测试一个隐私敏感的 AI 消费产品，月费 29 元，主打效率提升。"
  }'
```

当前模拟模型是 MVP 规则版本，用来跑通“目标人群 → 场景测试 → 可解释结果”的链路。
后续可以替换为因子图、真实反馈校准或更复杂的行为模型。

### Representative AI Agent sampling

`AI Agent sample size` 可以选择 `1-12`，它只表示本次实际交给 Ollama 判断的虚拟人数量，
不是系统中 Agent 的总数。每个新保存的 cohort 会保留最多 240 个加权分层候选基础 Agent。
系统根据地区、年龄、性别、城乡、收入以及三个关键 trait 的高/中/低分段进行无放回抽样，
并优先让不同虚拟人来自不同基础 Agent；只有候选基础 Agent 不足时才复用同一个人的其他 Persona。

每次运行 AI Agents 前，系统还会执行 30 次规则层重复分层抽样，并输出：

```text
candidate pool size
selected strata
candidate-pool coverage
mean rule probability
95% confidence interval
confidence interval width
mean vs full-cohort rule delta
sampling converged / needs review
```

这里的 convergence 只验证“代表性样本的规则估计是否稳定并贴近全量 cohort”，不会重复调用
Ollama 30 次。历史 cohort 会在首次再次运行时自动补建分层候选池。

`LLM stability repeats` 可以设置为 `1-5`。设置为 2 或以上时，系统会对同一批 Persona
重复调用 Ollama，并统计概率标准差、标签变化和不稳定 Agent 数。重复次数会近似成比例增加
运行时间；默认值 1 不做随机波动判断。

Hybrid 使用 `quality_gated_blend_v1`：正常 LLM 输出最高占 45%，标签、理由、因素或重复稳定性
出现问题时按 Agent 自动降权，fallback 的 LLM 权重为 0。界面和报告会显示本轮实际有效的
Rule / LLM 权重，而不是固定写成 55% / 45%。

每次 Rule 模拟还会自动执行 7 项 `Counterfactual benchmark`，检查提高价格、隐私、信任或
风险压力是否不会反向提高采用率，以及增强创新匹配或免费试用是否不会降低采用率。这是模型
内部方向一致性测试，不代表真实市场预测准确率。

### Agent Inspector

网页中的 Cohort 样本 ID、LLM 决策 Persona ID 和决策历史 ID 都可以点击。也可以在
`Agent Inspector` 中直接输入 `agent_...` 或 `persona_...`。Inspector 会显示：

```text
基础人口特征与版本
基础 Agent 权重、Persona 权重份额和本次 represented weight
人口规则估计 -> 地区/城市调节 -> Persona 调节 -> calibration 的完整 trait 计算链
每个 trait 的来源输入、置信度和最终有效值
population cell、公开数据文件、tags、lineage
地区、城市等级、Persona 和真实反馈调节记录
规则、LLM、Hybrid 概率以及 adopt/reject/uncertain 决策
该基础 Agent 的历史模拟决策
真实公开字段与模型派生字段的可信度区分
```

基础 Agent 可以直接查询：

```bash
curl http://127.0.0.1:8010/agents/agent_xxx
```

Persona 只存在于具体模拟记录中。使用 `simulation_id` 可以锁定该次决策：

```bash
curl "http://127.0.0.1:8010/agents/persona_xxx?simulation_id=sim_xxx"
```

存储的基础 traits 已经包含地区和城市调节；Inspector 会先反推出人口规则估计用于解释，
再按顺序展示 Persona 与 calibration deltas，所有调节只计算一次。

## Cohort Comparison (Stage 6)

网页的 `Cohort Comparison` 用来把 `2-6` 个已保存 Cohort 放在完全相同的 Scenario 和模型下比较。
这适合比较地区、年龄、性别、收入、城市等级或 trait 分层，但不是把几个人群直接合并成一个总人口。

使用顺序：

```text
1. 在 Cohort Builder 分别筛选目标人群并点击 Add to Comparison
2. 在 Cohort Comparison 勾选 2-6 个已加入的人群
3. 填写一个 Shared scenario
4. 点击 Run Comparison 查看 Rule 结果
5. 可选：设置 AI Agents per Cohort，点击 Run Comparison AI Agents
6. 点击 Generate Comparison Report 生成统一报告
```

Comparison 使用独立的人群池，新项目默认为空。`Save Cohort Only` 只保存单人群工作流，
不会自动出现在 Comparison；`Add to Comparison` 会复用当前已保存的 Cohort ID。若尚未保存，
系统只保存一次再加入；重复加入是幂等操作，不会创建重复 Cohort。
每条记录右侧的 `×` 可以把它从 Comparison 移除。移除是软删除，只清理待对比列表，
原 Cohort、历史 simulation 和报告仍然保留。

Comparison 列表中的一条记录代表一个 Cohort，也就是由许多 weighted Agents 组成的目标人群，
不是一个单独的底层 Agent。

`AI Agents per Cohort` 的范围是 `1-12`。例如选择 4 个 Cohort、填写 6，表示每个 Cohort
各运行 6 个代表性 Agent，而不是总共只运行 6 个，也不限制系统只能有 3 类 Agent。

对比结果包括：

```text
represented population 和人口统计口径
dynamic baseline
Rule probability
LLM probability（运行 AI Agents 后）
Hybrid / Final probability
confidence 和 risk flags
平均 trait 两两差值
factor contribution 两两差值
接受度、可信度和试点优先级排名
Cohort 重叠风险和版本兼容性
```

试点优先级是显式的决策辅助启发式，不是因果估计。若 Cohort 过滤条件可能重叠，报告会标记
`may overlap`，这时不能把 represented population 或 estimated adopters 相加。

规则对比 API：

```bash
curl -X POST http://127.0.0.1:8010/comparisons/run \
  -H "Content-Type: application/json" \
  -d '{
    "name":"地区目标人群对比",
    "cohort_ids":["cohort_a","cohort_b"],
    "scenario":"测试一个月费29元、提供7天试用的AI效率产品"
  }'
```

后续接口：

```text
GET  /comparisons
GET  /comparisons/{comparison_id}
POST /comparisons/{comparison_id}/run-agents
POST /comparisons/{comparison_id}/report
```

## 10. Report Generation

运行 simulation 后，可以点击 `Generate Report`，系统会生成一份 Markdown 报告。

报告内容包括：

```text
场景摘要
目标人群
人群规模
模拟结果
平均 traits
可信度
地区与城市调节
场景解析
关键解释
解释树
建议动作
当前限制
```

每个关键数据会附带结果含义，例如：

```text
acceptance score 属于高/中/低接受度
estimated adopters 代表多少潜在采用者
price_intensity 代表价格压力
privacy_intensity 代表隐私压力
overall confidence 代表这次模拟可作为多强的参考
```

也可以直接调用 API：

```bash
curl -X POST http://127.0.0.1:8000/reports/generate \
  -H "Content-Type: application/json" \
  -d '{
    "simulation_id": "sim_xxx"
  }'
```

查看报告列表：

```bash
curl http://127.0.0.1:8000/reports
```

## 11. Agent Orchestrator

页面 Chat 区域有两个按钮：

```text
Send       普通聊天问答，会调用本地 Ollama
Run Agent  自然语言任务编排，不依赖 Ollama，自动跑 cohort/simulation/report
```

示例输入：

```text
帮我分析广东 18-24 岁城市女性高收入人群，对月费 29 元 AI 学习助手的接受度
```

`Run Agent` 会自动完成：

```text
解析目标人群
构造 cohort filters
查询 synthetic agents
保存 cohort
解析 scenario
运行 simulation
生成 report
返回摘要和 Markdown 报告
```

也可以直接调用 API：

```bash
curl -X POST http://127.0.0.1:8000/agent/run \
  -H "Content-Type: application/json" \
  -d '{
    "message": "帮我分析广东 18-24 岁城市女性高收入人群，对月费 29 元 AI 学习助手的接受度"
  }'
```

当前 agent orchestrator 是可复现规则解析版本，不是 LLM function calling。后续可以让 Ollama 辅助解析更复杂的甲方需求。

## Dynamic Baseline

规则模型不再使用固定的 `0.48` 作为所有场景的起点。每次 simulation 都会生成
`baseline_profile`，由以下部分组成：

```text
global prior
+ product category adjustment
+ target population adjustment
+ historical feedback adjustment
= dynamic baseline
```

当前产品类别包括 AI 学习、AI 效率工具、消费订阅、电商、社交社区、金融、
医疗健康和通用产品。目标人群调节使用 cohort 的年龄、教育、付费场景收入和
城乡分布。历史反馈使用该 cohort 最新 calibration version 的有界行为偏置。

网页和报告会显示：

```text
baseline value
product category
baseline confidence
feedback records
component contribution
component source
component confidence
```

当前产品类别和人口调节仍属于 MVP 规则先验，报告会明确标注来源和较低可信度，
后续应使用真实采用率、调查和产品类别历史数据替换。

## 12. Feedback Calibration

运行 simulation 后，可以把真实测试结果提交回系统。

网页端在 simulation 区域提供：

```text
Actual adoption rate  真实采用率，范围 0-1，例如 0.18 代表 18%
Observed flags        观察到的问题标签，例如 price_resistance, trust_gap
Calibration notes     真实反馈说明
```

提交后系统会保存：

```text
predicted_adoption_rate
actual_adoption_rate
prediction_error
observed_flags
recommendation
calibration_version
```

`prediction_error = actual_adoption_rate - predicted_adoption_rate`。

例如模型预测采用率是 56%，真实采用率是 18%，误差就是 `-0.38`，说明模型明显高估。
提交反馈后，系统会为同一个 cohort 生成一条 `calibration_version`。后续该 cohort 的新 simulation 会自动把行为偏置放入 dynamic baseline，并把 trait/scenario deltas 应用于对应因子。行为偏置不会在评分结束后重复计算。结果中会显示：

```text
baseline adoption probability
calibrated adoption probability
trait deltas
scenario deltas
behavior delta
estimated adopters delta
```

下一次生成 report 时，报告会包含 `校准应用` 和 `校准反馈` 两部分。

也可以直接调用 API：

```bash
curl -X POST http://127.0.0.1:8000/calibration/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "simulation_id": "sim_xxx",
    "actual_adoption_rate": 0.18,
    "observed_flags": ["price_resistance"],
    "notes": "真实测试中价格阻力比模型预测更强。"
  }'
```

查看最近反馈：

```bash
curl http://127.0.0.1:8000/calibration/feedback
```

查看某个 cohort 的最新校准版本：

```bash
curl "http://127.0.0.1:8000/calibration/model?cohort_id=cohort_xxx"
```

这是当前版本的“真实反馈闭环”入口。它会把近期反馈转成保守的 cohort-level 参数覆盖层，但还不是完整重新训练；后续可以进一步更新 agent 权重、traits 分布、可信度和地区/城市调节规则。

## 13. 使用简单 RAG 知识库

RAG 的意思是 Retrieval-Augmented Generation，也就是“先检索资料，再让模型回答”。

这个项目使用的是简单 RAG：

1. 把 `docs/` 里的 `.txt` 文件切成较小片段
2. 保存到本地索引文件 `indexes/doc_chunks.json`
3. 用户提问时，用简单关键词匹配找到最相关的 top 3 片段
4. 只把这 3 个片段发给 Ollama

这样做比每次把所有资料都发给模型更轻量，也更接近真实知识库的工作方式。

### 添加资料

你可以把自己的资料放进 `docs/` 文件夹，例如：

```text
docs/my-notes.txt
docs/project-requirements.txt
```

目前只支持 `.txt` 文件。请使用 UTF-8 文本格式保存文件。

### 构建索引

添加或修改 `docs/` 里的资料后，需要重新运行：

```bash
python scripts/build_index.py
```

运行后会生成：

```text
indexes/doc_chunks.json
```

每个 chunk 包含：

```json
{
  "chunk_id": "chunk-1",
  "source_file": "assignment.txt",
  "content": "..."
}
```

如果没有先构建索引，调用 `/chat` 会返回：

```text
知识库索引不存在，请先运行 python scripts/build_index.py
```

## 8. 测试知识库功能

项目自带一个示例资料文件：

```text
docs/assignment.txt
```

可以这样测试：

先构建索引：

```bash
python scripts/build_index.py
```

再启动服务并提问：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"这个 assignment 需要在 report 里写什么？"}'
```

也可以测试资料中没有说明的问题：

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"这个 assignment 的截止日期是哪一天？"}'
```

如果资料里没有明确答案，AI 应该说明：

```text
资料中没有明确说明
```

如果没有检索到相关资料，`sources` 会返回空数组：

```json
{
  "reply": "...",
  "sources": []
}
```

你也可以直接查看索引文件，确认资料已经被切分：

```bash
cat indexes/doc_chunks.json
```

## 9. 查看回答来源

`sources` 表示这次回答使用了哪些知识库片段。每个来源包含：

```json
{
  "chunk_id": "chunk-1",
  "source_file": "assignment.txt",
  "preview": "资料片段前 120 个字符左右..."
}
```

`preview` 只显示片段开头的一小部分，不会返回完整长文本。

`sources` 可以帮助你检查回答可靠性：如果你问的是 report，来源应该来自包含 report 内容的文件或片段；如果来源和问题明显无关，就说明当前简单关键词检索可能没有找准资料。

判断模型是否用对资料时，可以看：

- `source_file` 是否是你期待的资料文件
- `preview` 是否包含和问题相关的关键词
- `sources` 是否为空

这个项目暂时不加入复杂 citation 系统，只返回简单来源信息，方便初学阶段理解和调试。

## 10. 查看对话记录

每次 `/chat` 成功返回后，项目会自动追加一条记录到：

```text
logs/conversations.jsonl
```

JSONL 的意思是 JSON Lines，也就是“一行一个 JSON”。这种格式适合保存很多条对话记录，之后也方便整理成训练或分析数据。

每条记录包含：

```json
{
  "timestamp": "2026-05-24T10:00:00+00:00",
  "user_message": "...",
  "assistant_reply": "...",
  "model_name": "qwen2.5:3b"
}
```

查看最近的对话记录：

```bash
tail -n 5 logs/conversations.jsonl
```

如果 `logs/` 文件夹不存在，程序会自动创建。如果保存日志失败，聊天接口仍然会正常返回，服务器端会打印 warning。

## 11. 提交修正答案

如果 AI 的回答不够好，或者回答错误，可以调用 `/feedback` 保存正确答案。

请求格式：

```json
{
  "user_message": "...",
  "assistant_reply": "...",
  "corrected_reply": "..."
}
```

示例：

```bash
curl -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "user_message":"这个 assignment 需要在 report 里写什么？",
    "assistant_reply":"需要写测试。",
    "corrected_reply":"Report should include the problem, proposed solution, app design, SharePoint data structure, testing process, screenshots, limitations, and future improvements."
  }'
```

如果 `corrected_reply` 是空的，接口会返回清楚的错误信息。

修正数据会追加保存到：

```text
train_data/corrections.jsonl
```

这个文件也是 JSONL 格式，也就是一行一个 JSON。每条记录包含用户问题、AI 原回答、修正后的正确回答、模型名称和时间。

这些数据以后可以整理成微调训练数据。不过当前项目只负责保存修正记录，暂时不做真正的微调。

查看最近的修正记录：

```bash
tail -n 5 train_data/corrections.jsonl
```

## 12. 转换成 SFT 训练数据

`train_data/corrections.jsonl` 是人工修正记录。它保存用户问题、AI 原回答、修正后的正确回答、模型名称和时间。

可以运行转换脚本，把修正记录转换成 supervised fine-tuning 常见的 chat-style JSONL 格式：

```bash
python scripts/convert_to_sft.py
```

输出文件是：

```text
train_data/sft_data.jsonl
```

`sft_data.jsonl` 中每一行也是一个 JSON，格式类似：

```json
{
  "messages": [
    {
      "role": "system",
      "content": "你是我的专属软件工程项目助手。请用清晰的中文回答，分步骤解释，语言要简单，适合初学者理解。"
    },
    {
      "role": "user",
      "content": "这里放 user_message"
    },
    {
      "role": "assistant",
      "content": "这里放 corrected_reply"
    }
  ]
}
```

转换时会使用 `corrected_reply`，不会使用 `assistant_reply`。原因是 `assistant_reply` 是模型原来的回答，可能是错误或不够好的；`corrected_reply` 才是你希望模型以后学习的正确答案。

脚本运行后会打印：

```text
Total read: ...
Converted: ...
Skipped: ...
```

查看转换结果：

```bash
tail -n 5 train_data/sft_data.jsonl
```

当前项目只生成训练数据文件，暂时不安装训练工具，也不真正开始微调。

## 13. 常见错误

如果 Ollama 没有运行，接口会返回清楚的错误信息，提示你先启动 Ollama。

如果模型没有下载，请运行：

```bash
ollama pull qwen2.5:3b
```

## 项目文件

- `main.py`：FastAPI API 代码
- `evaluation_harness.py`：评估数据迁移、导入、指标、分群误差和验证状态
- `docs/assignment.txt`：本地知识库示例资料
- `indexes/doc_chunks.json`：本地 RAG 检索索引，运行 `scripts/build_index.py` 后生成
- `logs/conversations.jsonl`：对话记录文件，第一次成功聊天后自动生成
- `train_data/corrections.jsonl`：修正答案记录文件，第一次提交 feedback 后自动生成
- `train_data/sft_data.jsonl`：SFT 格式训练数据，运行转换脚本后生成
- `scripts/build_index.py`：把 `docs/` 的 `.txt` 文件切成 chunks 并生成索引
- `scripts/convert_to_sft.py`：把修正记录转换成 SFT JSONL 的脚本
- `requirements.txt`：Python 依赖
- `README.md`：运行和测试说明

## Validation And Evaluation Harness (Stage 1, 2026-07-19)

这一阶段把项目从“能生成预测”推进到“能够检查预测误差”。Evaluation 工作台默认为空，
不会自动写入虚构市场结果。

网页使用流程：

1. 打开 `Model Evaluation（模型验证与评估）`。
2. 点击 `Download CSV Template` 下载字段模板。
3. 填写数据集名称、来源、许可、来源可信度并选择 CSV/JSON。
4. 如果文件是测试或合成数据，勾选 `Synthetic/demo dataset`。
5. 点击 `Import Evaluation Data`。
6. 选择数据集、`test/calibration/train/all` 分区和 Rule/LLM/Hybrid。
7. 点击 `Run Evaluation` 查看模型排名、细分人群误差和最大 case 误差。

每条记录必须包含：

```text
actual_adoption_rate   真实采用率，范围 0-1
```

生产评估还应提供：

```text
external_case_id       外部案例编号
sample_size            样本或事件数量，正整数
split                  train / calibration / test
source_confidence      来源可信度，范围 0-1
observed_start/end     真实结果观察周期
source / license       数据来源与使用许可
```

预测有两种接入方式：

```text
simulation_id
    自动冻结该 simulation 已保存的 Rule、LLM、Hybrid 概率和模型版本

rule_probability / llm_probability / hybrid_probability
    导入外部或历史预测，同时可填写对应 model_version
```

支持的细分字段：

```text
province, city, age_group, gender, income_band, education_level,
urban_rural, product_category
```

当前指标：

```text
MAE                加权平均绝对误差，越低越好
RMSE               对较大误差更敏感，越低越好
Brier score        概率平方误差，越低越好
Log Loss           概率分布损失，越低越好
Bias               正数表示整体高估，负数表示整体低估
Calibration error  预测概率与真实比例的分箱差距，越低越好
Within 10pp        误差不超过 10 个百分点的加权比例
```

Rule、LLM、Hybrid 覆盖的 case 不同时，系统会显示覆盖率，并优先使用三个模型都存在预测的
共同 case 排名，避免不公平比较。所有指标按 `sample_size` 加权；缺失样本量时临时使用权重 1，
同时降低数据质量状态。

验证状态：

```text
unvalidated    演示数据、非 test 分区或没有可用预测
needs_review   真实 test 数据存在，但样本、可信度或误差门槛未满足
validated      满足 prototype_adoption_gate_v1 的当前门槛
```

`validated` 只表示通过当前原型门槛，不等于外部科学认证。演示数据无论误差多低都只能显示：

```text
Engineering complete. Prediction validity is unvalidated.
```

当前原型门槛要求至少 30 个 test cases、500 个观测样本、每条记录都有 sample size、
完整观察周期、场景与 Cohort 上下文，数据集具有来源链接与许可，平均来源可信度不低于
0.60，并同时满足 MAE、绝对 Bias 和 Calibration Error 门槛。

导入限制和安全性：

```text
单文件最大 10MB
单次最多 10,000 条 records
逐行返回校验错误
任何一行无效时整批不写入
CSV/JSON 使用结构化解析器
```

每次评估保存 frozen case IDs、数据库 schema 版本、population/trait 版本、模型版本、
metric version 和确定性配置，因此历史结果可以审计和重放。当前数据库迁移版本为
`stage_1_evaluation_v1`，SQLite `PRAGMA user_version = 1`。

## Structured Scenario Builder (Stage 2, 2026-07-19)

Stage 2 把原来只有自由文本的 Scenario 升级为可确认、可追溯、可复用的
`ScenarioDefinitionV2`。原始文本仍然保留，但 Rule 和 LLM Agent 运行时会共同读取同一个
冻结版本，避免两个模型实际测试了不同条件。

网页使用流程：

1. 在 `Scenario（模拟场景）` 输入产品、目标行为、价格、优惠、数据授权和市场环境。
2. 点击 `Parse Scenario（解析场景）`；可选择是否使用本地 Ollama 补全规则无法识别的字段。
3. 检查结构化字段、字段来源、可信度、覆盖率和 `Unknown` 项。
4. `Save Draft` 保存待完善版本；`Confirm and Save` 保存可运行版本。
5. 每次再次保存都会生成新版本，旧版本不覆盖。可复制场景，删除操作只做软归档。
6. 选择已确认场景后运行 Rule 或 AI Agents，结果中的 `Scenario version trace` 会记录场景 ID
   与版本 ID。草稿不能通过 ID 直接运行，临时原始文本仍可兼容运行。

当前结构化字段包括：

```text
product / target_behavior
regular price / introductory price / promotion duration
free trial / privacy and data access
financial product conditions
market competition / economic outlook
evidence / field source / confidence / explicit unknowns
```

首期优惠和长期价格压力分开计算。例如首月 9.9 元、之后 49 元不会被当成永久月费 9.9 元；
报告会同时显示首期价格强度、恢复后的正常月费和首年有效月均价。市场竞争和宏观经济环境
现在会进入规则贡献、风险标签和解释，但系数仍是可审计的 MVP 假设，尚未被真实市场结果校准。

数据库迁移为 `stage_2_scenario_definition_v2`，SQLite `PRAGMA user_version = 2`。
新增 `scenarios` 与 `scenario_versions`，并在 `simulation_runs` 保存 `scenario_id` 和
`scenario_version_id`。正式删除采用归档策略，版本历史和已运行结果保持可追溯。

## Real Market Data Context (Stage 3, 2026-07-20)

Stage 3 为 Scenario 增加来源可追溯、带许可、不可变的真实市场数据快照。首个免费公开来源是
World Bank Data360 中的 World Development Indicators；同步不需要 API key，来源登记表保存
官方链接、许可、署名、更新时间、适用地域和商业使用状态。

当前接入的中国年度指标：

```text
GDP growth (annual %)
Inflation, consumer prices (annual %)
Unemployment, total (% of labor force)
Household final consumption expenditure growth (annual %)
```

网页使用流程：

1. 在 `Market Data（真实市场数据）` 点击 `Sync World Bank（同步世界银行）`。
2. 在 Scenario 区保留 `Use real market data`，选择 `Market data as-of date`。
3. 点击 `Preview Market Context`，检查覆盖率、时效、可信度、周期、地域、许可和来源链接。
4. 运行 Rule 或 AI Agents；结果会保存并显示同一个 `market_context_id` 和冻结快照 ID。
5. 自有 CSV/JSON 可通过 `Import Market Data` 导入；任何一行无效时整批不写入。

每个快照由来源、指标、地域、产品类别、周期和数值确定稳定 ID。重复同步只记录导入批次，
不会重复写入相同快照；历史模拟引用冻结的 `market_context_id`，以后数据更新也不会改变旧结果。

市场信号目前只提供有上限的宏观调节：需求信号最大影响约 4 个百分点，通胀和就业压力还会
与人群价格敏感度交互。它们不会直接充当产品采用率，也不会覆盖用户明确填写的经济环境。
缺失、过期或许可禁止的数据不会按 0 静默处理，而会降低覆盖率/可信度并显示警告。

主要 API：

```text
GET/POST /market/sources
GET/POST /market/indicators
POST     /market/snapshots/import
GET      /market/snapshots
POST     /market/world-bank/sync
POST     /market/context/preview
GET      /market/contexts/{market_context_id}
```

数据库迁移为 `stage_3_market_data_v1`，SQLite `PRAGMA user_version = 3`。新增来源、指标、
导入批次、快照和市场上下文表，并在 `simulation_runs` 保存 `market_context_id`。截至
2026-07-20，主数据库包含 31 条 2018-2025 年 World Bank Data360 中国快照；人口单元仍为
7,432，基础 Agent 仍为 140,266。

当前限制：WDI 是国家级年度宏观数据，不是城市级实时市场、产品转化率或真实用户反馈。
预测有效性仍需通过 Stage 1 导入真实的留出市场结果后才能验证。

## LLM Reason Quality (Stage 3.1, 2026-07-23)

Stage 3.1 修复了 LLM 虚拟人在金融相关场景中的解释误报。系统现在区分财务管理工具、
支付服务和投资/借贷/存款/保险产品；记账、预算、账单分析或储蓄建议不会再自动触发
投资市场风险、流动性和杠杆理由检查。

每个 Agent 会根据自身 traits 和实际场景字段获得独立的 `reason_requirements`。价格敏感人群
需要区分首期优惠与优惠结束后的长期价格；需要读取账单或消费数据的财务管理工具重点解释
数据授权、隐私与安全；真正的金融产品只检查场景中明确存在的风险、流动性、杠杆和保障条件。

质量门控分别显示：

```text
存在原因问题的 Agent
存在因素问题的 Agent
存在稳定性问题的 Agent
稳定性未验证（仅运行 1 次时）
```

首轮输出有原因或因素问题时，系统会执行一次专用理由修复。只有警告数量下降才会替换原结果；
若小模型仍未给出完整证据，系统追加带审计标记的结构化事实依据，不修改 LLM 概率。最终理由
必须包含至少两个本 Agent trait 名称与数值，并满足该 Agent 的场景证据要求。

QA：

```text
104/104 automated tests passed
Python compile, inline JavaScript parse and git diff checks passed
qwen2.5:3b live two-Agent financial-management replay: clean
reason issues 0/2, factor issues 0/2
```

这一质量状态只表示输出通过当前解释一致性检查，不代表采用概率已经被真实市场结果验证。

## Joint Trait Distributions (Stage 4, 2026-07-23)

Stage 4 将六个 latent traits 从共享人口规则造成的机械组合，升级为可版本化的联合分布。
每个基础 Agent 保持原 ID、人口属性和代表权重，但会获得由固定种子生成的相关残差，因此
相同人口标签下的虚拟人不再拥有完全相同的心理特征组合。

当前联合模型：

```text
version: joint_traits_structural_prior_v1
method: marginal_mean_balanced_correlated_residual_blend
evidence level: conservative_structural_prior
confidence: 0.30
seed: synthetic-population-joint-traits-v1
baseline retention: 0.55
```

模型会保留年龄、性别、城乡、教育和收入每个维度的一维加权均值，所有 trait 均限制在
`0-1`，人口权重不变。相关矩阵经过对称性、边界和正定性检查；实际残差相关与全国总体
相关分开显示，避免把人口结构效应误认为心理特征相关。

可追溯信息包括模型版本、固定种子、证据等级、来源引用、Agent 级 `pre_joint_traits`、
`joint_delta` 和冻结统计快照。Trait Data Calibration 面板展示结构先验、实际残差相关、
总体相关、覆盖率和科学边界；Agent Inspector 与报告展示单个 Agent 的联合分布调整。

数据库迁移：

```text
migration: stage_4_joint_trait_distribution_v1
SQLite user_version: 4
tables: trait_joint_models, trait_joint_statistics
agent column: trait_joint_model_version_id
script: .venv/bin/python scripts/apply_joint_traits.py --database database/population.db
```

QA：

```text
backup: database/backups/stage-4-joint-traits-20260723.db
backup SHA-256: ed5c9e7555ead9aafad6d17fead571685cee9892a7caa9b7bc188cf6278fe1ef
140,266 / 140,266 Agents migrated
total represented weight: 2,803,978,001.0 before and after
maximum one-way demographic mean drift: 4.12e-8
out-of-range trait rows: 0
database quick_check: ok
107/107 automated tests passed
Trait calibration API: 0.16 seconds after frozen-statistics and version-index optimization
Xiamen Siming Cohort query: 0.24 seconds, 77 Agents, 1,073,315 represented people
mobile 390px: no page-level horizontal overflow; wide tables scroll locally
browser console errors: 0
```

科学边界：当前矩阵是透明、低可信度的结构先验，不是基于中国联合微观调查拟合的经验矩阵。
公开 WVS 聚合数据只继续用于部分全国均值校准，不能识别联合相关。该阶段改善合成多样性和
模型可追溯性，但在接入许可合规的联合微观数据与真实市场结果前，不能据此宣称预测准确。

## Quality-gated LLM Baseline Residual (Stage 5, 2026-07-24)

Stage 5 不再让本地 LLM 输出未经校准的绝对采用率。Rule 继续根据动态 baseline、人口属性、
traits、场景和真实市场上下文计算透明基准；LLM 只判断该 Agent 相对 Rule 应向上或向下修正，
输出五级态度：

```text
-2 strongly_negative
-1 negative
 0 neutral
+1 positive
+2 strongly_positive
```

后端将五级态度转换为最大 `±0.8` log-odds 的有界残差，再乘以输出质量权重后应用到 Rule。
正常最高 LLM 残差权重为 `45%`；若态度与 drivers/barriers 净方向不一致，权重自动限制为
`10%`。理由、因素方向、场景证据和重复运行稳定性仍分别接受质量检查。旧记录继续按
`quality_gated_blend_v2_probability_source` 展示，新运行使用
`quality_gated_baseline_residual_v3`，不会篡改历史结果。

页面和报告现在区分：

```text
Rule probability
LLM stance and adjustment level
full residual candidate
residual quality weight
effective residual
Hybrid probability and final decision
stance / factor coherence warnings
```

若 Ollama 的批量质量修复漏掉某个 Agent，系统会使用本 Agent 的具体 traits 与场景字段生成
带审计标记的结构化理由，不再让缺失的模型响应绕过 QA。原始模型文本仍保存在审计记录中。

QA：

```text
113/113 automated tests passed
Python compile, inline JavaScript syntax and git diff checks passed
live qwen2.5:3b six-Agent financial-management replay:
Rule 46.64%, full residual candidate 44.11%, Hybrid 46.38%
effective LLM residual -0.26 percentage points
reason issues 0/6, factor issues 0/6, stance coherence issues 2/6
incoherent stance outputs were limited to 10% residual weight
390px viewport: document width 390px; wide tables scroll locally
browser console errors/warnings: 0
```

该阶段改善的是模型职责边界、内部一致性和可审计性，不等于预测准确率已被验证。没有真实
转化、续费或流失结果时，Rule 与 Hybrid 仍属于可解释先验；真实市场反馈应通过 Model
Evaluation 的留出集校准并验证。

## Continuous Agent Simulation (Stage 8, 2026-07-30)

Stage 8 可以让同一组 Persona 在多个时间点和 Scenario 中连续运行。普通模拟仍然是无状态的；
只有选择 `Continuous Agents（连续 Agent）` 后，上一周期的预测状态才会参与下一周期计算。

网页使用流程：

1. 完成 Cohort 筛选并准备 Scenario。
2. 选择 `Continuous Agents（连续 Agent）`。
3. 填写连续模拟名称和模拟日期，点击 `Start（开始）`。
4. 后续选择该已保存模拟，更新日期或 Scenario，点击 `Continue（继续）`。
5. 在结果中查看周期时间线以及每个 Persona 的购买、留存、流失和相对上一期变化。
6. `Delete（删除）` 只从活动列表移除，历史周期和状态仍保留。

关键约束：

```text
同一连续模拟固定 Cohort、Agent 数量和 Persona 名单
相同日期与相同 Scenario 不允许重复运行
模拟日期不能倒退
每个 Persona 必须追溯到真实存在的基础 synthetic Agent
模拟事件标记为 exploratory_not_observed
模拟事件不会写入 baseline_observations
真实反馈仍需通过独立反馈或评估入口提交
```

数据库迁移：

```text
migration: stage_8_continuous_agent_simulation_v1
SQLite user_version: 7
script: .venv/bin/python scripts/apply_continuous_simulation_schema.py \
  --database database/population.db
```

主要 API：

```text
GET    /continuous-simulations
GET    /continuous-simulations/{continuous_simulation_id}
DELETE /continuous-simulations/{continuous_simulation_id}
POST   /simulations/run-journey-agents
```

连续状态是有来源和版本的探索性预测，不是真实观测数据。它提高同一组 Persona 跨周期模拟的
一致性和可审计性，但在接入真实购买、续费和流失结果之前，不代表预测已被市场验证。

## Local Model Validation Suite (Stage 11.2, 2026-08-21)

Model Evaluation 工作区现在提供固定的 Quick Suite，用同一组 6-12 个 Virtual Humans、
三类产品案例和三次重复来比较 2-3 个本机 Ollama 模型。三类案例分别覆盖产品概念与实际价值、
首月优惠与恢复原价后的续费压力、以及隐私信任和数据边界。Custom Case 仍可用于单一自定义问题。

系统分别记录 JSON 成功、决策与概率一致性、trait 和生活背景依据、身份一致性、记忆隔离、
自然表达、重复稳定性、Persona 差异、延迟及跨模型一致性。自然回答不直接暴露 trait 数值或
内部采用概率；这些审计字段仍以结构化数据保存。每个 Virtual Human 同时显示稳定短 ID，便于
区分同名或近似显示名。中断后的 benchmark 会跳过已经持久化的样本，从断点继续。

这些指标衡量结构质量和 Persona 行为，不衡量真实市场预测准确率。真实准确率仍必须通过
Model Evaluation 导入有许可、带观察周期和上下文的留出市场结果来验证。

## Versioned Study Builder (Stage 12, 2026-08-22)

“研究设计 / Studies”工作区把一次性模拟升级为有版本的研究协议。研究者可以冻结研究问题、
假设、1–6 个已保存 Cohort、1–6 个已确认 Scenario 版本、目标行为阶段、Rule / LLM / Hybrid
预测矩阵、模型名称、样本数、重复次数和研究种子。单个版本最多执行 24 个任务，防止意外创建
不受控的本地推理作业。

关键状态与边界：

```text
draft: 可编辑协议，但不可运行
confirmed: 协议与研究单元已冻结，可运行合成探索研究
revision: 从已确认版本创建新的 draft，历史版本和运行结果保持不变
resume: 只执行 queued / failed 单元，不重复已完成单元
observed_validation_protocol: 只创建观测计划，不能触发合成预测
synthetic Study output: 永远不会自动写入真实证据、baseline 或 Evaluation 数据集
Evaluation link: 只能由研究者显式关联已经导入的数据集
```

主要 API：

```text
GET  /studies/options
POST /studies/preview
GET  /studies
POST /studies
GET  /studies/{study_id}
PUT  /studies/{study_id}/draft
POST /studies/{study_id}/confirm
POST /studies/{study_id}/revise
POST /studies/{study_id}/runs
GET  /study-runs/{study_run_id}
POST /study-runs/{study_run_id}/resume
POST /studies/{study_id}/evaluation-links
GET  /studies/{study_id}/export.json
```

Stage 12 开发运行使用隔离数据库：

```bash
SYNTHETIC_POPULATION_DB=database/population-stage12.db \
  .venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8011
```

当前迁移为 `stage_12_study_builder_v1`，SQLite `user_version` 为 12。Stage 11 的
`population-stage11.db` 和 schema-7 稳定库均未迁移。

## Virtual Human Experience And Naturalness Follow-up (Stage 12, 2026-08-23)

虚拟人工作区现在会在每次进入时重新读取最多 500 个已保存 Cohort，并可按名称、地区过滤、
描述或 Cohort ID 搜索，不再受原先默认 25 条列表限制。激活区同时显示当前 `已用/12` 和剩余
名额；达到上限时会提示先归档，不会让失败的激活请求看起来像“没有更新”。

qwen3 访谈提示升级为 `virtual_human_interview_v3`：回答只补充本轮新增信息，最多自然引用一个
生活背景，不再每轮复述职业、家庭和预算。不同虚拟人使用稳定但不同的表达节奏；qwen3 初次
生成温度为 `0.45`，修复重试为 `0.60`。

每条回答新增两项结构化审计字段：

```text
max_recent_answer_similarity: 与最近 3 条本人回答的最大文本相似度
experience_grounded: 第一人称历史经历是否有本人的支持记忆
```

相似度达到 `72%`、出现系统字段/概率式表达或无依据个人经历时，单人访谈会定向重写；如果
重写后仍声称不存在的经历，则强制使用有来源边界的结构化回答。该保护不会把模拟访谈当成
真实用户证据，也不改变人口事实、traits、数据库 Schema 或 Stage 12 Study 协议。

## Observed Validation Sources (Stage 13, 2026-08-23)

Model Evaluation 新增“已核验观测源”。中国本地市场参考采用 World Bank Global Findex 2025
中国数据（2024 年调查，DOI `10.48529/8qab-jz64`）：从官方公开国家 CSV 提取 11 个人群分组、
88 个加权指标，覆盖账户、数字支付、储蓄、借贷、在线购买、互联网与安全等主题。公开汇总没有
各分组精确样本分母，因此这批指标只进入 reference 表，不伪装成 Evaluation cases，也不会自动
校准模型。微观数据的 4,020 个案例受单独点击条款约束，本仓库不重新分发。

真实交易回归使用 2025 年发布的 COFINFAD（DOI `10.17632/mhb4zn3258.1`，CC BY 4.0）：
48,723 名客户、3,159,157 笔 2023 年交易，被可复现地聚合成 142 个时间分区案例。客户按首次
交易日期切为 34,775 train / 6,740 calibration / 7,208 test。结果字段定义为
“首次交易后第 61–90 天至少一次真实交易”，不是数据源中的 `churn_probability`，也不是确认的
账户注销。由于国家、产品和结果定义不匹配，它永久标记为 `external_benchmark_only`。
发布方页面标记 CC BY 4.0，实际核验下载镜像标记 ODC-By；系统同时保留两项许可元数据。

兼容性门会让所有不匹配的外部基准保持 `unvalidated`，即使误差指标很好，也不能宣称当前产品
已验证或触发自动校准。Stage 13 API：

```text
GET  /observed-validation/sources
POST /observed-validation/findex-china/import
POST /observed-validation/cofinfad/import
```

开发数据库为 `database/population-stage13.db`，SQLite `user_version` 为 13。

## Virtual Human Conversation Realism (Stage 14, 2026-08-23)

虚拟人访谈提示升级为 `virtual_human_interview_v4`。首轮回答现在以真实受访者的表达顺序组织：
先说态度，再结合已有档案描述具体使用情境，随后说明实际价值、主要顾虑和下一步行动条件；
追问只补充新信息，不再把场景、人物标签或上一轮结论重新念一遍。

系统会拦截“对于这个场景”“在这个前提下”“我之前提到过”等研究报告式套话，也会检查首轮
回答是否具备足够的对话深度。模型输出过短、模板化或不自然时，会先定向重写；仍未达标则换成
自然语言兜底。职业只作为宽泛背景使用，不能据此编造任职单位、志愿经历、客户往来、漏还账单
或历史产品使用经历。只有档案或记忆中已有依据时，才允许把这些内容写成第一人称事实。

新增审计字段：

```text
conversation_depth_sufficient: 回答是否包含与当前轮次相称的具体信息和决策链
inference_source: 可区分 grounding_guard 与 conversation_guard 两类安全兜底
```

这次升级不修改数据库 Schema，也不把虚拟人表达当作真实用户证据。

## Conversation Quality Suite (Stage 14.1, 2026-08-23)

虚拟人工作区新增“对话质检”页，将真人感从单个示例判断升级为可保存、可比较的质量评测。
内置 `conversation_realism_zh_v1` 标准题库，共 24 个中文访谈场景，覆盖产品价值、价格、
隐私、信任、试用、拒绝和追问。为避免误触发长测试，每次只允许选择 1–3 个虚拟人和 1–6 题，
最多生成 18 条回答。

每条结果保存模型、`virtual_human_interview_v5` 提示版本、虚拟人、题目、回答、推理来源、
延迟和以下独立指标：

```text
natural_answer
conversation_depth_sufficient
experience_grounded
identity_consistent
max_run_similarity（通过阈值 < 60%）
automatic_score / passed
```

研究者可以为单条回答分别录入 1–5 分的自然度、具体度、一致性和可信度，评分会进入运行汇总。
质检运行与人工评分保存在独立表中，可用提示版本和模型名称比较后续优化，但仍只衡量合成对话
质量，不证明虚拟人与真实用户一致，也不代表市场预测准确率。

Stage 14.1 将数据库升级至 Schema 14。API：

```text
GET  /virtual-humans/quality-suite
GET  /virtual-humans/quality-runs
GET  /virtual-humans/quality-runs/{quality_run_id}
POST /virtual-humans/quality-runs
POST /virtual-humans/quality-results/{quality_result_id}/ratings
```

## Grounded Virtual Human Generation (Stage 14.2, 2026-08-24)

虚拟人访谈提示升级为 `virtual_human_interview_v6`，并在服务端建立
`virtual_human_fact_plan_v1` 事实白名单。单人访谈、群体研究和对话质检现在走同一条生成链：
首轮生成、逐句事实校验、只修改问题句的局部修复，以及最终的确定性句子保护。模型不能再用
偏好/顾虑记忆证明产品使用史，也不能把不确定的“求学或职业起步”选择成确定身份，或把地区、
职业扩写成单位、日常任务、时间压力和量化效果。

审计会区分 `direct`、`local_repair`、`sentence_guard` 和 `fallback`，并记录安全句保留率、
模型字符保留率、替换/补充句数量和失败原因。审计只保存原始回答哈希与长度，不持久化未通过的
危险正文或完整事实值。模型新生成的 `product_experience`、`life_event` 和
`historical_decision` 记忆会被拒绝。

最终有限验收 `vhquality_3d0592e5ed4b6c44`（1 个虚拟人 × 5 题，`qwen3:4b-instruct`）：

```text
direct: 60%
local repair: 40%（2/2 成功）
full fallback: 0%
model answer retained: 80%
naturalness / depth / grounding / identity / similarity pass: 100%
225/225 automated tests passed
database quick_check: ok; SQLite user_version: 14
```

本阶段没有数据库迁移、人口数据修改或 Stage 11 长基准重跑。以上结果只证明合成对话的内部
质量门槛通过，不证明虚拟人等同真实用户，也不证明市场预测准确。

## Product-Specific Virtual Human Dialogue (Stage 14.3, 2026-08-24)

访谈提示升级为 `virtual_human_interview_v7`，质检题库升级为
`conversation_realism_zh_v3`。系统会从当前问题和场景提取具体产品对象，例如“简历、招聘信息、
语音、面试记录、交易记录、睡眠、日程、摘要和待办”。场景存在这些对象时，回答至少要自然提到
一个，不能只重复“数据边界、保存多久、能否删除”等任何产品都能套用的话术。

缺少产品对象会触发句子级局部修复，未被标记的原句继续保留。修复只能使用场景已经出现的对象；
对于场景没有承诺的能力，回答必须使用“是否、能否”等询问或条件表达，不能把它说成现有功能。
质检页新增“Product-specific”指标，并在 v3 目标中要求 `product_specificity_rate=100%`。

本阶段 227/227 项自动测试通过；一次不落库的 `qwen3:4b-instruct` 实测直接生成了包含“简历、
招聘信息、语音、面试记录”的回答，产品具体性和事实落地均通过。Schema 仍为 14。

## Human Narrative Dialogue (Stage 14.4, 2026-08-24)

首轮访谈提示升级为 `virtual_human_interview_v8`，目标是 260–500 个汉字、7–10 个自然句子。
回答顺序改为真人访谈式叙述：先说想不想用，再结合有依据的身份背景或假设场景说明实际价值，
随后表达价格、隐私或使用成本带来的犹豫，最后给出试用、比较、继续或放弃的行动条件。追问仍保持
60–220 字，不会每轮都重复完整人物背景。

系统同时增加单条回答内部重复句检查。模型复制开头或结论时，只删除后出现的重复句，不再插入
“没有明确依据”等系统式安全说明。对于“刚毕业、在某地做某工作”“平时月底算账头疼”“清楚
记得以前担心过”等间接经历说法，仍要求档案或记忆支持；场景没有声明试用时长时，也不能自行写成
“试用两周/一个月”。

本阶段 230/230 项自动测试通过。最终不落库实测形成了“心动—涨价犹豫—交易记录隐私—免费
试用—继续条件”的完整叙述，且产品具体性、内部去重、经历落地和场景边界全部通过。数据库
Schema 仍为 14，未运行 Stage 11 长基准。

## Virtual Human Connection Recovery (Stage 14.5, 2026-08-27)

虚拟人工作区的 Cohort、档案、单人访谈、多人调研、质检与历史请求统一使用连接感知的请求入口。
8011 服务停止时，页面会保留已经加载的访谈和尚未保存的输入，显示“本地服务连接已中断”提示，
并提供“重新连接”按钮，不再直接暴露 `Failed to fetch`。

服务恢复后，“重新连接”会先检查 `/health`，再重新加载 Cohort、虚拟人、访谈和多人调研数据；
如果当前位于质检页，也会恢复题库和历史评测。虚拟人工作区的旧 Stage 9 / Schema 8 文案同步更新
为 Stage 14 / Schema 14。

浏览器验证覆盖了真实停服、断线提示、服务重启和原页面恢复，23 条访谈记录在恢复后仍可读取。
231/231 项自动测试通过；没有运行 Ollama 生成测试、Stage 11 长基准或数据库迁移。

## Persona-Differentiated Virtual Humans (Stage 14.6, 2026-08-27)

每个虚拟人现在都有稳定的 `persona_voice_fingerprint_v1` 表达指纹。系统根据档案身份与 traits
确定六种表达原型之一，并固定其开场方式、句子节奏、推理顺序、可选语气词和禁用模板。表达指纹
只改变“怎么说”，不能新增个人经历、产品功能或场景事实。访谈提示升级为
`virtual_human_interview_v9`，结构化兜底也应用同一指纹。

对话质检升级为 `conversation_realism_zh_v5`。当至少三个不同虚拟人回答同一个标准场景时，系统
计算跨人格两两相似度、最大/平均相似度和差异化通过率，并单独显示人工评分覆盖率。Stage 14.6
目标只有在自动质量门槛、跨人格差异和全部人工评分同时满足后才会通过，自动结果不会冒充真人验证。

本阶段 234/234 项自动测试通过。唯一一次有限模型验证
`vhquality_8055b7efc8510d0e` 使用 3 个虚拟人 × 1 个“财务数据授权”场景：三个表达原型全部不同，
自动通过率 100%，跨人格最高相似度 35.35%（门槛 68%），整段兜底率 0%。其中两条回答仍触发
句子保护，人工评分覆盖率为 0%，因此 `stage_14_6_target_met=false`。没有运行 Stage 11 长基准，
数据库 Schema 保持 14。

## Scenario-Bounded Virtual Human Dialogue (Stage 14.7, 2026-08-27)

访谈提示升级为 `virtual_human_interview_v10`。服务端会从当前问题和场景提取一个只读商业条件：
明确出现的金额、是否提供试用，以及场景点名的数据用途或共享对象。模型不能自行添加 29 元等价格、
断言未说明的收费方式、把“希望先体验”写成产品已经提供免费试用，也不能把假设的数据用途说成事实。
“会不会共享给第三方”“如果能先体验”等问题和条件表达仍然允许。

句子保护现在根据场景条件和虚拟人的表达指纹生成替换句，不再统一补写“产品明确提供免费试用”。
局部修复协议还要求每一个指定句号编号都必须返回替换文本，避免模型只修一半。对话质检升级为
`conversation_realism_zh_v6`，新增单条 `scenario_boundary_sufficient` 和汇总
`scenario_boundary_rate`，界面显示 `Scenario-grounded`。

本阶段 237/237 项自动测试通过。唯一一次有限对照验证
`vhquality_5dc848d358db427d` 使用 3 个虚拟人 × 1 个财务数据授权场景：场景边界、自动质量、事实落地
和人格差异化均为 100%，跨人格最高相似度 13.42%，整段兜底率 0%。其中 1 条完成局部修复、2 条
仍使用句子保护，直接通过率为 0%；人工评分覆盖率仍为 0%。最后增加的“每个编号必须返回”协议只做了
自动测试，没有再启动第二轮模型验证。数据库 Schema 保持 14，没有运行 Stage 11 长基准。

## Expression Naturalness Guard (Stage 14.8, 2026-08-27)

访谈提示升级为 `virtual_human_interview_v11`。系统现在把“事实有依据”和“说得像真人”分开检查：
即使人口属性本身正确，也不能写成“我作为18到24岁年轻人在某地生活”式档案朗读；不能把目标字段
原样说成“符合我控制长期支出的目标”；隐私顾虑也不能使用“卖给家人”等语义不通的夸张对象。

职业、年龄、地区和收入档位只允许影响判断，不能自动推出“收入不太稳定”“每天忙、时间值钱”等
新的生活事实。命中问题时，系统保存具体句号编号和原因，只让局部修复改写这些句子；失败后的人格化
句子保护也使用同一问题清单。质检升级为 `conversation_realism_zh_v7`，新增
`expression_natural`、表达问题数量和 `expression_naturalness_rate`，界面显示
`Expression-natural`。

本阶段 240/240 项自动测试通过。唯一一次有限验证
`vhquality_5b0e291443902e29` 使用 3 个虚拟人 × 1 个财务数据授权场景：自动表达自然度、场景边界、
事实落地和人格差异化均显示 100%，跨人格最高相似度 19.54%，整段兜底率 0%；1 条完成局部修复，
2 条使用句子保护，直接通过率仍为 0%。检查回答后又发现“收入不太稳定”和“每天忙、时间值钱”两个
漏检变体，现已加入规则和测试，但没有再启动第二轮模型验证。人工评分覆盖率仍为 0%，系统没有代替
真实评审填写分数。数据库 Schema 保持 14，没有运行 Stage 11 长基准。

## Repair-Efficient Virtual Human Generation (Stage 14.9, 2026-08-27)

访谈提示升级为 `virtual_human_interview_v12`。原来互相重叠的长规则被压缩成七条硬边界，并新增由
当前场景生成的商业表达与下一步指引：场景没有价格时不主动谈收费，没有提供试用时不再要求回答以
试用收尾。首答目标调整为 200–380 个汉字、6–8 个完整句子，要求价值、顾虑和行动各说清一项，
不靠虚构生活经历凑篇幅。

局部修复解析兼容数组、句号编号映射和单句替换三种 JSON。对于只有篇幅不足、没有事实问题的初稿，
最终代码不再替换最后一句，而是冻结全部原句，只允许追加 1–2 个不重复的新句。质检升级为
`conversation_realism_zh_v8`，新增 `direct_or_local_repair_rate`、`sentence_guard_rate` 和
`stage_14_9_automatic_target_met`。

本阶段 242/242 项自动测试通过。唯一一次有限验收
`vhquality_69429dadc585c598` 使用 3 个虚拟人 × 1 个财务数据授权场景：场景边界、事实落地、表达自然
和人格差异化均为 100%，跨人格最高相似度 16.89%，整段兜底率 0%。但直接通过率仍为 0%，直接或
局部修复率 33.33%，句子保护率 66.67%，因此 Stage 14.9 自动目标没有通过。两条干净初稿唯一问题是
只有 112 和 141 个汉字；追加式短答修复在该次运行后完成，只做了自动测试，没有再次运行模型。
人工评分覆盖率仍为 0%，数据库 Schema 保持 14，也没有运行 Stage 11 长基准。

## Hybrid Short-Answer Repair (Stage 14.10, 2026-08-27)

本阶段只运行了一次计划内的 3 个虚拟人 × 1 个财务数据授权场景验收：
`vhquality_ee72dd20da54bf6f`。该运行使用已提交的提示 v12 和质检 v8；其中一条短初稿完整保留
4/4 原句并追加两句，一条直接通过，第三条因同时存在“回答过短”和“生硬复述人物目标”而在局部
替换后仍然过短，最终进入句子保护。自动质量、事实落地、场景边界、表达自然和人格差异均为
100%，跨人格最高相似度 23.56%，整段兜底率 0%；但直接或局部修复率为 66.67%，句子保护率为
33.33%，因此自动门槛未通过。

根据该唯一失败路径，提示升级为 `virtual_human_interview_v13`。当短答同时含有事实或表达问题时，
系统现在会在同一次模型局部修复中要求：只替换指定问题句、保留其他安全原句，并追加 1–2 个不重复
的新句。单纯因为篇幅不足不再把最后一个安全句列为替换目标；修复轨迹新增 `hybrid_repair_mode`，
可与纯 `extension_repair_mode` 区分。

当前 243/243 项自动测试通过。修复完成后没有再次启动模型批次，避免在有限额度下反复验证；因此
不能宣称 Stage 14.10 自动目标已通过。人工评分覆盖率仍为 0%，没有用系统分数代替真实评审；数据库
Schema 保持 14，也没有运行 Stage 11 长基准。

## v13 Bounded Validation (Stage 14.11, 2026-08-27)

提示 v13 的唯一一次确认验收为 `vhquality_e0c91964500b5121`，仍采用 3 个虚拟人 × 1 个财务数据
授权场景和 `qwen3:4b-instruct`。纯追加和“替换问题句 + 追加短答”两条路径都被实际触发：两条回答
完成局部修复，一条因模型在混合修复中仍把未声明的数据用途条件写成产品事实而进入句子保护。

该运行的事实落地、场景边界、表达自然、产品具体性和人格差异均为 100%，跨人格最高相似度
16.10%，整段兜底率 0%。但直接通过率为 0%，直接或局部修复率为 66.67%，句子保护率为 33.33%，
模型原句保留率为 33.33%，因此自动目标仍未通过；人工评分覆盖率仍为 0%。

本阶段不再增加提示规则。当前本机只有 `qwen3:4b-instruct` 和更弱的 `qwen2.5:3b`，剩余问题归入
小模型指令遵循能力限制。下一步是在确认磁盘和运行资源后，经用户同意下载一个 8B 级 instruct 模型，
再用同一 3×1 场景进行公平对照。数据库 Schema 保持 14，没有运行 Stage 11 长基准。

## Human Review Workbench (Stage 15, 2026-08-28)

对话质检页新增真人盲评工作台。评审开始后，界面会隐藏虚拟人姓名与职业、模型名称、自动分数和
生成修复路径，只保留匿名样本编号、产品或场景、访谈问题与回答。队列按“评测运行 + 评审人”稳定
排序；同一评审人再次进入时会恢复自己的评分和下一条未完成样本，也可以跳过或返回修改。

每条回答由真实评审分别填写自然度、具体度、一致性和可信度四个 1–5 分维度，并可多选以下问题
标签：模板化表达、重复同一观点、内容空泛、虚构个人经历、超出场景信息、前后立场不一致、像在
复述人物档案、语气不自然。系统不会根据自动检查代填真人分数。

后端新增匿名评审队列 API：

```text
GET /virtual-humans/quality-runs/{quality_run_id}/review?reviewer={reviewer}
```

评分仍通过现有 rating API 保存，并新增 `issue_tags` 字段。为保持 SQLite Schema 14 不变，标签以
`conversation_human_review_v1` 版本化 JSON 编码在现有 `conversation_quality_ratings.note` 字段中；
读取时会还原为干净的 `note` 和 `issue_tags`，旧的纯文本备注仍兼容。质检版本升级为
`conversation_realism_zh_v9`。

汇总新增真人提交数、评审人数、问题标签计数和真人评审门槛。门槛要求当前运行全部样本都有真人
评分，且四个维度的平均分均达到配置阈值。开发验证覆盖匿名字段隔离、队列稳定性、断点续评、标签
校验、旧备注兼容、进度汇总和 UI 显隐。243/243 项自动测试通过；浏览器验证了进入盲评、跳过和
退出恢复，未保存测试评分。稳定数据库仍为 `database/population-stage13.db`，Schema 14，人工评分
覆盖率仍为 0%。本阶段没有运行 Ollama 生成批次、Stage 11 长基准或数据库迁移。

## Anchored Human Review Rubric (Stage 15.1, 2026-08-29)

真人盲评新增 `conversation_human_review_rubric_v1` 量表。自然度、具体度、一致性和可信度分别显示
1、3、5 分的文字锚点，帮助评审区分“明显有问题”“基本可用”和“高质量”，2 分与 4 分选项也改为
“较差”和“良好”，避免不同评审人对数字含义各自猜测。界面同时强调不要根据是否认同回答观点打分，
只评价表达、信息、逻辑和事实边界。

任何维度选择 1–2 分时，前端和评分 API 都要求至少选择一个问题标签。这样低分必然带有可执行的
原因，后续可以判断应修复模板化、重复、空泛、虚构经历、场景越界、立场冲突、档案复述还是语气
问题，而不会只得到一个无法定位的平均分。匿名队列 API 同时返回 `rubric_version` 和 `rubric`；
数据库 Schema 与既有评分存储格式保持不变。

243/243 项自动测试通过。浏览器 QA 复用了现有 Codex 内置项目标签，验证量表展示和低分归因拦截后
退出，没有创建额外浏览器窗口，也没有保存测试评分。本阶段没有启动模型生成或 Stage 11 长基准。
稳定数据库中新完成的 `vhquality_a99bcf2512244515` 包含一个虚拟人的三个 value 场景：自动通过率
100%，但三条全部进入句子保护，人工评分覆盖率仍为 0%。其中仍可观察到场景外交易记录表达，说明
下一步必须先由真实评审标注，不能把自动 100% 当成真人质量结论。
