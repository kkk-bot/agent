import unittest

from fastapi.testclient import TestClient

from main import app


class BilingualUiLabelTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
