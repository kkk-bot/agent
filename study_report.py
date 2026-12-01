"""Portable, deterministic Study report. No LLM claims or external resources."""

import html
import json

from study_comparison import probability
from consumer_product import FACTORS, PRODUCT_TYPES

SOURCE_LABELS = {"specification": "产品规格", "test_report": "测试报告", "review": "用户评价", "competitor": "竞品资料"}


def esc(value):
    return html.escape(str(value if value is not None else '未知'), quote=True)


def percent(value):
    return f'{value * 100:.1f}%' if probability(value) is not None else '未知'


def product_sources_section(proposal):
    sources = proposal.get("product_sources")
    if not sources:
        return ""
    parts = ["<h3>产品资料与出处</h3>"]
    documents = sources.get("documents", [])
    if documents:
        parts.append("<p>本次选用的资料 " + "、".join(f"{esc(doc['title'])} v{esc(doc['version'])}" for doc in documents) + "</p>")
    if not sources["hits"]:
        message = "资料检索暂不可用。" if sources["status"] == "unavailable" else "本次没有匹配的资料片段。"
        parts.append(f"<p>{message}</p>")
    citations = set(proposal.get("cited_chunk_ids", []))
    for hit in sources["hits"]:
        first, last = hit["start_line"], hit["end_line"]
        line = str(first) if first == last else f"{first}–{last}"
        label = "已引用" if hit["chunk_id"] in citations else "检索结果"
        parts.append(f"<article><h4>{esc(hit['title'])} · v{esc(hit['version'])} · 第 {esc(line)} 行</h4>"
                     f"<p class='meta'>{esc(SOURCE_LABELS.get(hit['source_type']))} · {label} · 片段 {esc(hit['chunk_id'])}</p>"
                     f"<blockquote>{esc(hit['content'])}</blockquote></article>")
    for conflict in proposal.get("source_conflicts", []):
        parts.append(f"<p>{esc(conflict)}</p>")
    return "".join(parts)


def duration_checks_section(proposal):
    claims = proposal.get("duration_check", {}).get("claims", [])
    verified = [claim for claim in claims if claim.get("evidence")]
    if not verified:
        return ""
    parts = ["<h3>时长声明核验</h3>"]
    for claim in verified:
        source = claim["evidence"]
        location = esc(source["title"])
        if "line" in source:
            location += f" · v{esc(source['version'])} · 第 {esc(source['line'])} 行"
        parts.append(f"<article><h4>{esc(claim['label'])} · 已匹配依据</h4><p>{esc(claim['statement'])}</p>"
                     f"<p class='meta'>{location}</p><blockquote>{esc(source['statement'])}</blockquote></article>")
    return "".join(parts)


def research_context_section(context):
    interviews = context["interviews"]
    proposal = context["proposal"]
    parts = ['<section><h2>研究 Agent 的路径与依据</h2>']
    parts.append(f'<p>{esc(proposal.get("reason"))}</p>')
    if change := proposal.get("fact_change"):
        label = "售价测试" if change["field"] == "price" else "规格测试"
        parts.append(f'<p>{label} · {esc(change["before"])} → {esc(change["after"])}</p>')
    elif proposal.get("shared_product_facts"):
        parts.append('<p>两版使用同一份商品信息。</p>')
    if proposal.get("change"):
        parts.append(f'<p>建议改动（模型提出的假设）：{esc(proposal["change"])}</p>')
    if interviews:
        citations = set(proposal.get("cited_message_ids", []))
        links = [f'<a href="#quote-{index}">[访谈 {index}]</a>'
                 for index, item in enumerate(interviews, 1) if item["message_id"] in citations]
        parts.append('<p>Agent 版本依据 ' + ' '.join(links) + '</p>')
        parts.append('<h3>虚拟访谈引述</h3><p>这些回答来自合成受访者，用于生成待验证假设。</p>')
        for index, item in enumerate(interviews, 1):
            parts.append(f'<article id="quote-{index}"><h4>[访谈 {index}] {esc(item["cohort"])} · '
                         f'{esc(item["display_name"])}</h4><p>{esc(item["question"])}</p>'
                         f'<blockquote>{esc(item["answer"])}</blockquote>'
                         f'<p class="meta">第 {esc(item["round"])} 轮 · 会话 {esc(item["session_id"])} · '
                         f'消息 {esc(item["message_id"])} · 来源 {esc(item["model_name"])}</p></article>')
    else:
        parts.append('<p>本次从单一方案开始。</p>' if proposal.get("single_scenario")
                     else '<p>本次采用已有 A/B 方案直接比较。</p>')
    parts.append(product_sources_section(proposal))
    parts.append(duration_checks_section(proposal))
    if search := context.get("market_search"):
        parts.append('<h3>公开网页来源</h3>')
        parts.append(f'<p>{esc(search["message"])}</p><p class="meta">搜索词 {esc(search["query"])} · '
                     f'{esc(search["provider"])} · {esc(search["searched_at"])}</p>')
        for index, item in enumerate(search["sources"], 1):
            parts.append(f'<article><h4>[网页 {index}] <a href="{esc(item["url"])}">{esc(item["title"])}</a></h4>'
                         f'<p>{esc(item["description"])}</p><p class="meta">页面日期：{esc(item["page_date"] or None)}</p></article>')
    parts.append('</section>')
    return ''.join(parts)


def render_study_report(package, *, research_context=None):
    study = package['study']
    version = study['current_version']
    runs = [r for r in package['run_details'] if r['study_version_id'] == version['study_version_id']]
    run = max(runs, key=lambda r: r['created_at']) if runs else None
    comparison = (run or {}).get('comparison', {})
    rows = comparison.get('rows', [])
    cells = version.get('cells', [])
    valid = [r for r in rows if probability(r.get('primary_probability')) is not None]
    scenario_names = (research_context or {}).get('scenario_names', {})

    def scenario_label(row):
        return esc(scenario_names.get(row['scenario_version_id'], row['scenario_name']))

    title = f"{study['name']} · 消费产品研究报告"
    parts = [f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f5f8;color:#172533;font:16px/1.65 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}}
main{{max-width:1100px;margin:24px auto;background:white;padding:40px}}h1{{font-size:28px}}h2{{margin-top:32px;font-size:21px;border-bottom:1px solid #ccd6df;padding-bottom:8px}}
p,li,td,dd{{overflow-wrap:anywhere}}a{{color:#155a96}}.notice{{border-left:5px solid #a75b00;padding:12px;background:#fff4df}}.meta{{color:#526171;font-size:13px}}.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border-bottom:1px solid #cdd6df;padding:10px;text-align:left;vertical-align:top}}th{{background:#eef3f7}}dt{{font-weight:600}}dd{{margin-left:0;margin-bottom:10px}}
@media(max-width:600px){{main{{margin:0;padding:18px}}table{{min-width:900px}}h1{{font-size:24px}}}}
@media print{{@page{{size:A4 landscape;margin:14mm;@bottom-center{{content:counter(page) " / " counter(pages);font-size:9pt}}}}body{{background:white;font-size:11pt}}main{{margin:0;padding:0;max-width:none}}.scroll{{overflow:visible}}table{{min-width:0!important;table-layout:fixed;font-size:9pt}}th,td{{padding:5px}}tr{{break-inside:avoid}}thead{{display:table-header-group}}h2,h3,dt{{break-after:avoid}}dd{{break-before:avoid}}.screen-only{{display:none}}a{{color:inherit;text-decoration:none}}}}
</style></head><body><main><h1>{esc(title)}</h1>
<section><h2>Executive Summary · 执行摘要</h2>
<p class="notice"><strong>合成探索结果</strong>：用于形成待验证的产品假设，不代表真实购买率，也不构成上线或市场规模承诺。</p>
<p>当前版本有 {len(cells)} 个冻结比较格；所选运行中 {len(valid)}/{len(rows)} 个格具有完整概率结果。{'尚无当前版本运行，请先运行研究。' if run is None else '缺失或失败项不会按零计算，详情见比较矩阵。'}</p></section>
<p class="meta">研究版本：{esc(version['study_version_id'])}；运行：{esc((run or {}).get('study_run_id'))}；运行状态：{esc((run or {}).get('status'))}；导出时间：{esc(package['exported_at'])}</p>
<p class="screen-only">此文件无需联网即可阅读。使用浏览器“打印”，选择“另存为 PDF”；建议 A4 横向。手机可左右滑动矩阵。</p>
<section><h2>研究问题与比较口径</h2><p>{esc(version.get('research_question'))}</p>
<p>假设（未验证）：{esc(version.get('hypothesis') or '未知')}</p><p>结果阶段：{esc(version.get('outcome_stage'))}。概率以当前格的人群为口径；重复均值不是新增受访样本。差值单位为百分点，相对变化以基准概率为分母，零基准为未知。</p>
<p>基准场景版本：{esc(comparison.get('baseline_scenario_version_id'))}。只在同一人群、执行模式与模型内比较。运行时间：{esc((run or {}).get('created_at'))}；真实观测时间窗口：未验证。</p></section>''']
    if research_context is not None:
        parts.append(research_context_section(research_context))
    cohorts = {c['cohort_id']: c for c in cells}
    scenarios = {c['scenario_version_id']: c for c in cells}
    has_scenario_comparison = len(scenarios) > 1
    parts.append('<section><h2>目标人群定义</h2>')
    for cell in cohorts.values():
        snapshot = cell['cohort_snapshot']
        parts.append(f'<h3>{esc(cell["cohort_name"])}</h3><p>冻结人群权重：{esc(snapshot.get("total_weight"))}；匹配 Agent 数：{esc(snapshot.get("matched_agents"))}</p><p>筛选条件：{esc(json.dumps(snapshot.get("filters", {}), ensure_ascii=False))}</p>')
    parts.append('</section><section><h2>产品方案与已声明阻力</h2><p>以下来自冻结的研究输入，不是模拟发现或真实用户反馈；未提供因子贡献证据时，不对主要阻力作因果排名。</p>')
    for cell in scenarios.values():
        snapshot = cell['scenario_snapshot']
        definition = snapshot.get('definition', {})
        product = definition.get('consumer_product', {})
        parts.append(f'<h3>{scenario_label(cell)}</h3><p class="meta">{esc(cell["scenario_version_id"])}</p><p>{esc(snapshot.get("raw_text"))}</p><dl>')
        for key, label in [('value_proposition','价值主张'),('usage_context','使用场景'),('purchase_barriers','已声明购买阻力'),('alternatives','替代方案'),('risks','风险')]:
            parts.append(f'<dt>{label}</dt><dd>{esc(product.get(key) or "未知")}</dd>')
        pricing = definition.get('pricing', {})
        periods = {'monthly':'每月','yearly':'每年','daily':'每天','one_time':'一次性','unknown':'未知'}
        parts.append(f'<dt>产品类型</dt><dd>{esc(PRODUCT_TYPES.get(product.get("type"), "未知"))}</dd><dt>计费方式与价格</dt><dd>{esc(periods.get(pricing.get("billing_period"), "未知"))}；标准价格 {esc(pricing.get("regular_amount"))} {esc(pricing.get("currency"))}；优惠价格 {esc(pricing.get("introductory_amount"))}</dd>')
        declared = [f'{FACTORS.get(key, key)}：{entry.get("detail", "")}' for key, entry in product.get('factors', {}).items() if entry.get('state') == 'declared']
        parts.append(f'<dt>已声明可选因素（输入条件）</dt><dd>{esc("；".join(declared) or "未知")}</dd></dl>')
    matrix_title = '方案比较矩阵' if has_scenario_comparison else '各人群模拟结果'
    matrix_note = '请沿同一人群查看方案相对基准的变化。' if has_scenario_comparison else ''
    difference_headers = '<th>差值</th><th>相对变化</th>' if has_scenario_comparison else ''
    parts.append(f'</section><section><h2>{matrix_title}</h2><p>{matrix_note}覆盖权重为冻结合成人群权重，重叠人群和重复运行不得直接加总。</p><div class="scroll"><table><thead><tr><th>证据行 / 人群</th><th>方案 / 执行</th><th>结果</th>{difference_headers}<th>有效重复 / 权重</th><th>状态 / 失败</th></tr></thead><tbody>')
    for index, row in enumerate(rows, 1):
        delta = row.get('absolute_difference')
        relative = row.get('relative_change')
        differences = ''
        if has_scenario_comparison:
            difference_text = '未知' if delta is None else f'{delta * 100:+.1f} 个百分点'
            relative_text = '未知' if relative is None else f'{relative * 100:+.1f}%'
            differences = f'<td>{difference_text}</td><td>{relative_text}</td>'
        parts.append(f'<tr id="evidence-{index}"><td>[{index}] {esc(row["cohort_name"])}</td><td>{scenario_label(row)}<br>{esc(row["execution_mode"])} {esc(row.get("model_name") or "")}<br>{esc(row["scenario_version_id"])}</td><td>{percent(row.get("primary_probability"))}</td>{differences}<td>{row["valid_repeats"]}/{row["expected_repeats"]}<br>{esc(row.get("covered_weight"))} / {esc(row.get("cohort_weight"))}</td><td>{esc(row["status"])}；失败 {row["failed_repeats"]}<br>{esc("；".join(f["message"] for f in row.get("failures", [])))}</td></tr>')
    if not rows:
        parts.append(f'<tr><td colspan="{7 if has_scenario_comparison else 5}">未知：当前研究版本没有运行结果。</td></tr>')
    parts.append('</tbody></table></div></section>')
    journey_results = [cell for cell in (run or {}).get('cells', [])
                       if (cell.get('result') or {}).get('behavior_journey')]
    if journey_results:
        parts.append('<section><h2>行为旅程与周期</h2>')
        for cell in journey_results:
            result = cell['result']
            parts.append(f'<h3>{esc(cell["cohort_name"])} · {scenario_label(cell)}</h3>')
            if timeline := result.get('continuous'):
                parts.append(f'<p class="meta">连续模拟 {esc(timeline["timeline_id"])} · '
                             f'周期 {esc(timeline["period_number"])} · {esc(timeline["as_of"])}</p>')
            parts.append('<ul>')
            for stage in result['behavior_journey'].get('stage_results', []):
                rule = stage.get('rule_unconditional_probability')
                model = stage.get('hybrid_unconditional_probability')
                parts.append(f'<li>{esc(stage.get("label") or stage.get("stage"))} '
                             f'· 规则 {percent(rule)} · 混合 {percent(model)}</li>')
            parts.append('</ul>')
        parts.append('</section>')
    parts.append('<section><h2>机会人群与决策建议</h2><p>以下是同一人群内的方案差异，不跨模型排名，也不表示统计显著性。正差值不一定是改善，例如流失率上升需要警惕。</p><ul>')
    findings = 0
    for index, row in enumerate(rows, 1):
        if row['scenario_version_id'] == comparison.get('baseline_scenario_version_id'):
            continue
        delta = row.get('absolute_difference')
        if delta is None:
            text = '比较证据不完整，先补齐失败或缺失项，暂不选择优胜方案。'
        elif abs(delta) < 1e-12:
            text = '与基准结果相同；本次规则未区分方案，不能据此认定真实效果相同。'
        else:
            text = f'相对基准的{version.get("outcome_stage")}概率变化为 {delta * 100:+.1f} 个百分点；建议把该人群与方案作为真实访谈或小规模试验的待验证组合，不直接做上线结论。'
        parts.append(f'<li>{esc(row["cohort_name"])} / {scenario_label(row)}：{esc(text)} <a href="#evidence-{index}">[证据 {index}]</a></li>')
        findings += 1
    if not findings and rows and len(scenarios) == 1:
        parts.append('<li>本次仅测试一个方案，可查看各目标人群的模拟结果。</li>')
    elif not findings:
        parts.append('<li>缺少可比较的实验方案结果；先完成至少一个人群的基准与实验方案运行。</li>')
    parts.append('</ul></section><section><h2>后续问题与限制</h2><ul><li>哪些已声明阻力能由真实访谈或行为记录验证？当前结果没有可支持因果解释的因子贡献证据。</li><li>样本、人口基准与产品使用人群是否匹配？合成人群权重不能直接用于市场规模预测。</li><li>未估计置信区间或统计显著性；Rule 重复一致只说明可重复，不证明预测准确。</li><li>可选因素可能仅用于描述，不保证已经参与评分。</li><li>即使关联真实观测数据，本报告仍保持合成探索标识；未执行兼容性审核与预测校准升级。</li></ul></section></main></body></html>')
    return ''.join(parts)
