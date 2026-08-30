import re
import unittest

from fastapi.testclient import TestClient

from main import app


class BilingualUiLabelTests(unittest.TestCase):
    def test_homepage_uses_persistent_workspace_navigation(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        for workspace in (
            "overview",
            "population",
            "virtual-humans",
            "simulation",
            "studies",
            "results",
            "data",
            "assistant",
        ):
            self.assertIn(f'data-workspace-target="{workspace}"', html)
        for workspace in (
            "overview",
            "population",
            "virtual-humans",
            "simulation",
            "studies",
            "results",
            "data",
            "assistant",
        ):
            self.assertIn(f'data-workspace-panel="{workspace}"', html)
        self.assertIn("const WORKSPACE_CONFIG", html)
        self.assertIn("function setActiveWorkspace", html)
        self.assertIn("function selectedWorkspaceFromHash", html)
        self.assertIn('setActiveWorkspace("results")', html)
        self.assertIn('setActiveWorkspace("population", {scroll: false})', html)

    def test_workspace_shell_preserves_research_context_and_responsive_layout(
        self,
    ) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        for element_id in (
            "appContextCohort",
            "appContextScenario",
            "appContextMode",
            "appContextModelSelect",
            "workspaceTitle",
            "workspaceDescription",
        ):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("function updateAppContext", html)
        self.assertIn("function selectedModelName", html)
        self.assertIn("function loadOllamaModels", html)
        self.assertIn('fetch("/ollama/models")', html)
        self.assertIn("model_name: selectedModelName()", html)
        self.assertIn(".app-sidebar {", html)
        self.assertIn(".app-topbar {", html)
        self.assertIn("@media (max-width: 1100px)", html)
        self.assertIn("@media (max-width: 760px)", html)
        for element_id in (
            "vhProfilesTab",
            "vhInterviewTab",
            "vhResearchTab",
            "vhQualityTab",
            "vhHistoryTab",
            "vhHistoryStatus",
            "vhProfileRoster",
            "vhCohortSearch",
            "vhChatMessages",
            "vhResearchResults",
            "vhQualityResults",
            "vhQualityConfiguration",
            "vhReviewWorkbench",
            "vhReviewReviewerInput",
            "vhReviewCard",
            "vhReviewRubric",
            "vhReviewIssueTags",
            "vhReviewSaveButton",
            "vhConnectionBanner",
            "vhReconnectButton",
        ):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn("data-delete-history-session-id", html)
        self.assertIn("data-delete-history-research-id", html)
        self.assertIn("删除访谈历史", html)
        self.assertIn("删除多人调研历史", html)
        self.assertIn("function activateVirtualHumans", html)
        self.assertIn('virtualHumanFetch("/cohorts?limit=500")', html)
        self.assertIn("剩余 ${remainingSlots} 个名额", html)
        self.assertIn("function runVirtualHumanResearch", html)
        self.assertIn("Conversation Quality Suite（对话真实性评测）", html)
        self.assertIn("function runConversationQuality", html)
        self.assertIn('virtualHumanFetch("/virtual-humans/quality-suite")', html)
        self.assertIn("Human Review Workbench（真人盲评工作台）", html)
        self.assertIn("function startConversationQualityReview", html)
        self.assertIn("function saveConversationQualityReview", html)
        self.assertIn("/review?reviewer=", html)
        self.assertIn("vhQualityConfiguration.hidden = true", html)
        self.assertIn('appContextModelSelect.closest(".context-item").hidden = true', html)
        self.assertIn(".context-item[hidden]", html)
        self.assertIn("评分锚点真人盲评的 Stage 15.1 工作区", html)
        self.assertIn("不要根据自己是否认同回答打分", html)
        self.assertIn("2 · 较差", html)
        self.assertIn("4 · 良好", html)
        self.assertIn("出现 1–2 分时，请至少选择一个问题标签", html)
        self.assertIn("Cross-persona max", html)
        self.assertIn("Persona differentiated", html)
        self.assertIn("Scenario-grounded", html)
        self.assertIn("Expression-natural", html)
        self.assertIn("Direct or local", html)
        self.assertIn("Sentence guard rate", html)
        self.assertIn("Automatic rule pass", html)
        self.assertNotIn('"Automatic pass"', html)
        self.assertIn("自动规则检查通过率", html)
        self.assertIn("尚未完成人评", html)
        self.assertIn("真人评审未达到质量门槛", html)
        self.assertIn("当前人评覆盖率为", html)
        self.assertIn("不代表回答已经被真人确认真实、自然或可信", html)
        self.assertIn("Human review coverage", html)

    def test_virtual_human_workspace_explains_and_recovers_connection_loss(
        self,
    ) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("Runtime schema 14", html)
        self.assertIn("本地服务连接已中断", html)
        self.assertIn("重新连接", html)
        self.assertIn("function virtualHumanFetch", html)
        self.assertIn("function reconnectVirtualHumanWorkspace", html)
        self.assertIn(
            'vhReconnectButton.addEventListener("click", reconnectVirtualHumanWorkspace)',
            html,
        )
        self.assertNotIn("当前 Stage 9 数据库", html)

    def test_homepage_registers_core_english_chinese_labels(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn('"Population basis": "人口基础"', html)
        self.assertIn('"population base version": "人口底盘版本"', html)
        self.assertIn('"Cohort Builder": "人群构建器"', html)
        self.assertIn('"Factor graph contributions": "因子图贡献"', html)
        self.assertIn('"Reason": "决策理由"', html)
        self.assertIn('"Confidence": "可信度"', html)
        self.assertIn('"Conditional": "阶段转化率"', html)
        self.assertIn('"Cumulative": "累计到达率"', html)
        self.assertIn('"LLM residual": "LLM 残差修正"', html)
        self.assertIn("MutationObserver", html)
        self.assertIn("applyBilingualUiLabels(document)", html)
        self.assertIn("renderAgentFactorList", html)
        self.assertIn("来源 Agent：", html)
        self.assertIn("Save Cohort Only", html)
        self.assertIn("Add to Comparison", html)
        self.assertIn("addCurrentCohortToComparison", html)
        self.assertIn("Added same Cohort ID to Comparison", html)
        self.assertIn("Hybrid / Final Decision", html)
        self.assertIn("LLM 原始解释", html)
        self.assertIn("decision mismatches", html)
        self.assertIn("LLM signal quality", html)
        self.assertIn("LLM output quality", html)
        self.assertIn("Agents with reason issues", html)
        self.assertIn("Agents with factor issues", html)
        self.assertIn("Agents with stability issues", html)
        self.assertIn(
            '"Agents with reason issues": "存在原因问题的 Agent"',
            html,
        )
        self.assertIn("LLM stability repeats", html)
        self.assertIn("Counterfactual benchmark", html)
        self.assertIn("effective LLM weight", html)
        self.assertIn("decision-consistency-detail", html)
        self.assertIn(
            "const warningRows = [...reasonWarnings, ...factorWarnings, ...coherenceWarnings]",
            html,
        )
        self.assertIn('"Model Evaluation": "模型验证与评估"', html)
        self.assertIn('id="evaluationDatasetSelect"', html)
        self.assertIn('id="importEvaluationButton"', html)
        self.assertIn('id="runEvaluationButton"', html)
        self.assertIn("loadEvaluationDatasets()", html)
        self.assertIn("renderEvaluationResult", html)
        self.assertIn('fetch("/evaluation-datasets/import"', html)
        self.assertIn('fetch("/evaluations/run"', html)
        self.assertIn("Prediction validity: unvalidated", html)
        self.assertIn("Evidence & Calibration（证据与校准）", html)
        self.assertIn('id="evidenceSummaryResults"', html)
        self.assertIn('fetch("/evidence/summary")', html)
        self.assertIn('fetch("/calibration-candidates")', html)
        self.assertIn("LLM 与模拟结果永远不能直接校准 baseline", html)
        self.assertIn("if (!root) return;", html)
        self.assertIn(
            "Joint Trait Distribution（心理特征联合分布）", html
        )
        self.assertIn("Achieved residual（实际残差）", html)
        self.assertIn("Joint delta", html)
        self.assertIn("structural prior（结构先验）", html)
        self.assertIn(
            '<h3>Factor graph contributions</h3>\n'
            '          <div class="status">',
            html,
        )
        self.assertIn(
            '<h3>Explanation tree</h3>\n'
            '          <div class="table-scroll">',
            html,
        )

    def test_favicon_request_does_not_create_a_browser_console_404(self) -> None:
        response = TestClient(app).get("/favicon.ico")

        self.assertEqual(response.status_code, 204)

    def test_location_selects_wait_for_data_and_ignore_stale_requests(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn('<select id="provinceFilter" disabled>', html)
        self.assertIn("Loading...（加载中）", html)
        self.assertIn("let locationRequestVersion = 0;", html)
        self.assertIn("requestVersion !== locationRequestVersion", html)
        self.assertIn(
            "cohortFields.city.disabled = data.cities.length === 0 || isAutoSelectedMunicipality;",
            html,
        )

    def test_continuous_timeline_compares_periods_and_supports_ai_analysis(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("Latest period comparison（最新周期对比）", html)
        self.assertIn("AI period conclusion（AI 周期结论）", html)
        self.assertIn("Scenario parameter changes（场景参数变化）", html)
        self.assertIn("Target stage changed（目标阶段已变化）", html)
        self.assertIn("Observed simulated difference（观测到的模拟差异）", html)
        self.assertIn("AI interpretation hypothesis（AI 解释假设）", html)
        self.assertIn("Current decision（当前决策）", html)
        self.assertIn("Analyze latest change with AI（AI 分析最新变化）", html)
        self.assertIn("continuousDecisionDistribution", html)
        self.assertIn("analyzeContinuousComparison", html)
        self.assertIn("/analyze-latest", html)
        self.assertIn("period.comparison", html)

    def test_market_data_workspace_and_simulation_controls_are_wired(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        for element_id in (
            "useMarketDataInput",
            "marketAsOfInput",
            "previewMarketContextButton",
            "marketSourceSelect",
            "marketFileInput",
            "syncWorldBankButton",
            "marketDataResults",
        ):
            self.assertIn(f'id="{element_id}"', html)
        self.assertIn('fetch("/market/world-bank/sync"', html)
        self.assertIn('fetch("/market/context/preview"', html)
        self.assertIn("...simulationMarketPayload()", html)
        self.assertIn("renderMarketContext(data.market_context", html)

    def test_churn_is_rendered_as_a_terminal_branch_without_cumulative_rate(
        self,
    ) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn('const isChurn = stage.stage === "churn"', html)
        self.assertIn(
            "isChurn ? '<span class=\"status\">—（不适用）</span>'",
            html,
        )
        self.assertIn(
            "流失是与留存并列的终局分支，不是后续阶段，"
            "因此不显示累计到达率。",
            html,
        )

    def test_journey_warning_columns_keep_readable_horizontal_text(
        self,
    ) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn(".journey-result-table {", html)
        self.assertIn("min-width: 1460px;", html)
        self.assertIn(".journey-agent-table {", html)
        self.assertIn("word-break: normal;", html)
        self.assertIn(
            '<table class="result-table journey-result-table">',
            html,
        )
        self.assertIn(
            '<table class="result-table journey-agent-table">',
            html,
        )

    def test_agent_decision_headers_have_stable_readable_columns(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn(".agent-decision-table {", html)
        self.assertIn("min-width: 1420px;", html)
        self.assertIn("table-layout: fixed;", html)
        self.assertIn(".agent-decision-table .consistency-column", html)
        self.assertIn(".agent-decision-table .reason-column", html)
        self.assertIn('<col class="llm-column">', html)
        self.assertIn(
            '<span class="table-heading-en">LLM stance / residual</span>',
            html,
        )
        self.assertIn(
            '<span class="table-heading-zh">LLM 态度 / 残差</span>',
            html,
        )

    def test_journey_feedback_fields_have_aligned_bilingual_layout(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn(".journey-feedback-grid {", html)
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr));", html)
        self.assertIn('<div class="journey-feedback-grid">', html)
        self.assertIn(
            '<span class="journey-feedback-label-en">Eligible people</span>',
            html,
        )
        self.assertIn(
            '<span class="journey-feedback-label-zh">阶段分母人数</span>',
            html,
        )
        self.assertIn(
            '<span class="journey-feedback-title-zh">行为阶段反馈</span>',
            html,
        )
        self.assertLess(
            html.index('for="journeyFeedbackSource"'),
            html.index('for="journeyFeedbackDenominator"'),
        )

    def test_analysis_and_journey_labels_have_chinese_mappings(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        expected_mappings = {
            "Stage": "阶段",
            "Reached population": "到达人口",
            "Drop-off": "阶段流失",
            "Stage explanation": "阶段解释",
            "target stage": "目标阶段",
            "journey bottleneck": "旅程瓶颈",
            "Parsing confidence": "解析可信度",
            "Freshness": "数据时效",
            "Case": "检查项",
            "Factor": "因子",
            "Demographic estimate": "人口统计估计",
            "Journey target": "旅程目标",
            "actual stage rate": "真实阶段转化率",
        }
        for english, chinese in expected_mappings.items():
            self.assertIn(f'"{english}": "{chinese}"', html)

    def test_literal_ui_labels_are_mapped_or_already_bilingual(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        registry = html[
            html.index("const UI_ZH_LABELS"):
            html.index("const BILINGUAL_UI_SELECTOR")
        ]
        registered = set(
            re.findall(r'^\s*"([^"]+)":', registry, flags=re.MULTILINE)
        )
        literal_labels = {
            value.strip()
            for value in re.findall(
                r"<(?:h[1-4]|th|button)[^>]*>([^<${}]+)</",
                html,
            )
        }
        missing = {
            value
            for value in literal_labels
            if value
            and re.search(r"[A-Za-z]", value)
            and "（" not in value
            and value not in registered
            and value != "&times;"
        }

        self.assertEqual(missing, set())

    def test_dynamic_select_and_status_labels_are_bilingual(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("Low（低） (<= ${p25})", html)
        self.assertIn("Typical（典型） (${p25} - ${p75})", html)
        self.assertIn("High（高） (>= ${p75})", html)
        self.assertIn("Custom range（自定义范围）", html)
        self.assertIn(
            "No imported datasets（暂无已导入数据集）",
            html,
        )
        self.assertIn("Rule（规则模型）", html)
        self.assertIn("test（测试集）", html)
        self.assertIn("个基础 Agent", html)

    def test_confirmed_saved_scenario_does_not_require_free_text(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("function runnableScenarioPayload()", html)
        self.assertIn("savedVersionCanRunWithoutText", html)
        self.assertGreaterEqual(html.count("...scenarioPayload"), 3)
        self.assertNotIn(
            'simulationStatus.textContent = "Enter a scenario."',
            html,
        )

    def test_unchanged_saved_scenario_disables_save_actions(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("function scenarioEditorSnapshot()", html)
        self.assertIn("function scenarioHasUnsavedChanges()", html)
        self.assertIn("function refreshScenarioSaveButtons()", html)
        self.assertIn(
            "savedScenarioEditorSnapshot = scenarioEditorSnapshot()",
            html,
        )
        self.assertIn(
            "No changes detected. Save Draft and Confirm and Save are disabled.",
            html,
        )
        self.assertIn(
            'scenarioNameInput.addEventListener("input", markScenarioEditorDirty)',
            html,
        )

    def test_study_builder_freezes_versions_and_exposes_evidence_boundary(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        html = response.text
        for marker in (
            'id="studyBuilderPanel"',
            'id="studyCohortOptions"',
            'id="studyScenarioOptions"',
            'id="previewStudyButton"',
            'id="confirmStudyButton"',
            'id="linkStudyEvaluationButton"',
            "function studyProtocolPayload()",
            "function pollStudyRun(runId)",
            "不会自动成为观测证据",
        ):
            self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main()
