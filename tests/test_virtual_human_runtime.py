import json
import sqlite3
import unittest

from population_db import DATABASE_SCHEMA_VERSION

from population_db import init_database, select_representative_agents
from virtual_human_runtime import (
    VIRTUAL_HUMAN_MIGRATION_ID,
    activate_profiles,
    aggregate_group_research,
    append_message,
    build_virtual_human_report_section,
    create_group_research_run,
    create_interview_session,
    delete_group_research_history,
    delete_interview_session_history,
    get_group_research_run,
    get_interview_session,
    init_virtual_human_schema,
    interview_answer_similarity,
    interview_context,
    is_natural_interview_answer,
    list_profiles,
    persist_interview_turn,
    relevant_memories,
    runtime_context_for_personas,
    save_group_member_result,
    save_memory,
    unsupported_personal_experience,
    validate_interview_output,
)


TRAITS = {
    "innovation_adoption": 0.68,
    "price_sensitivity": 0.47,
    "privacy_concern": 0.56,
    "risk_aversion": 0.44,
    "trust_need": 0.53,
    "social_influence": 0.49,
}


class VirtualHumanRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        init_database(self.connection)
        self._seed()
        init_virtual_human_schema(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def _seed(self) -> None:
        self.connection.execute(
            """
            INSERT INTO population_cells (
                cell_id, country, region_level, province, province_code,
                city, city_code, county, county_code, urban_rural, year,
                population, source_file, created_at
            ) VALUES (
                'cell-vh', 'China', 'county', '福建省', '35', '厦门市',
                '3502', '思明区', '350203', 'urban', 2020, 100000,
                'fixture', '2026-08-02'
            )
            """
        )
        candidates = []
        for index, gender in enumerate(("female", "male", "female"), start=1):
            agent_id = f"source-vh-{index}"
            traits = {**TRAITS, "innovation_adoption": 0.55 + index * 0.08}
            self.connection.execute(
                """
                INSERT INTO synthetic_agents (
                    agent_id, cell_id, country, region_level, province, city,
                    county, year, age_group, gender, urban_rural,
                    education_level, income_band, weight, traits_json,
                    confidence, tags_json, sources_json, version, created_at
                ) VALUES (?, 'cell-vh', 'China', 'county', '福建省', '厦门市',
                    '思明区', 2020, '25-34', ?, 'urban', 'high', 'middle',
                    ?, ?, 0.7, '[]', '[]', 'fixture', '2026-08-02')
                """,
                (agent_id, gender, 10000 * index, json.dumps(traits)),
            )
            candidates.append(
                {
                    "agent_id": agent_id,
                    "country": "China",
                    "region_level": "county",
                    "province": "福建省",
                    "city": "厦门市",
                    "county": "思明区",
                    "year": 2020,
                    "age_group": "25-34",
                    "gender": gender,
                    "urban_rural": "urban",
                    "education_level": "high",
                    "income_band": "middle",
                    "weight": 10000 * index,
                    "traits": traits,
                }
            )
        cohort_result = {
            "sampling_candidates": candidates,
            "sample_agents": candidates,
        }
        self.connection.execute(
            """
            INSERT INTO cohorts (
                cohort_id, name, description, filters_json, result_json,
                matched_agents, total_weight, created_at
            ) VALUES ('cohort-vh', 'Stage 9 test', '', '{}', ?, 3, 60000, '2026-08-02')
            """,
            (json.dumps(cohort_result, ensure_ascii=False),),
        )
        self.connection.commit()
        self.cohort = {
            "cohort_id": "cohort-vh",
            "filters": {},
            "result": cohort_result,
        }

    def _activate(self, count: int = 3):
        agents = select_representative_agents(
            self.cohort,
            count,
            seed="stage9-runtime-test",
        )
        return activate_profiles(
            self.connection,
            cohort_id="cohort-vh",
            agents=agents,
        )

    def test_schema_is_idempotent_and_preserves_population(self) -> None:
        before = self.connection.execute(
            "SELECT COUNT(*), SUM(weight) FROM synthetic_agents"
        ).fetchone()
        init_virtual_human_schema(self.connection)
        init_virtual_human_schema(self.connection)
        after = self.connection.execute(
            "SELECT COUNT(*), SUM(weight) FROM synthetic_agents"
        ).fetchone()

        self.assertEqual(tuple(before), tuple(after))
        self.assertEqual(
            self.connection.execute("PRAGMA user_version").fetchone()[0],
            DATABASE_SCHEMA_VERSION,
        )
        self.assertEqual(
            self.connection.execute(
                "SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?",
                (VIRTUAL_HUMAN_MIGRATION_ID,),
            ).fetchone()[0],
            1,
        )

    def test_activation_keeps_identity_and_population_facts_stable(self) -> None:
        first = self._activate(3)
        second = self._activate(3)

        self.assertEqual([item["profile_id"] for item in first], [item["profile_id"] for item in second])
        self.assertEqual([item["display_name"] for item in first], [item["display_name"] for item in second])
        self.assertEqual(len({item["display_name"] for item in first}), 3)
        self.assertEqual(len(list_profiles(self.connection)), 3)
        for left, right in zip(first, second):
            self.assertEqual(left["immutable_facts"], right["immutable_facts"])
            self.assertEqual(left["traits"], right["traits"])
            self.assertEqual(left["current_version"], 1)

    def test_interview_messages_and_memories_are_profile_scoped(self) -> None:
        profiles = self._activate(2)
        first_session = create_interview_session(
            self.connection,
            profile_id=profiles[0]["profile_id"],
            title="价格访谈",
        )
        second_session = create_interview_session(
            self.connection,
            profile_id=profiles[1]["profile_id"],
            title="隐私访谈",
        )
        first_message = append_message(
            self.connection,
            session_id=first_session["session_id"],
            role="agent",
            content="我希望先试用。",
        )
        append_message(
            self.connection,
            session_id=second_session["session_id"],
            role="agent",
            content="我担心数据授权。",
        )
        save_memory(
            self.connection,
            profile_id=profiles[0]["profile_id"],
            session_id=first_session["session_id"],
            source_message_id=first_message["message_id"],
            memory_type="preference",
            content="倾向先试用再决定",
        )

        first_context = interview_context(
            self.connection,
            first_session["session_id"],
            "是否愿意先试用",
        )
        second_memories = relevant_memories(
            self.connection,
            profile_id=profiles[1]["profile_id"],
        )

        self.assertEqual(len(first_context["relevant_memories"]), 1)
        self.assertEqual(second_memories, [])
        self.assertEqual(len(get_interview_session(self.connection, first_session["session_id"])["messages"]), 1)
        self.assertEqual(len(get_interview_session(self.connection, second_session["session_id"])["messages"]), 1)

    def test_deleting_interview_history_removes_derived_records_only(self) -> None:
        profile = self._activate(1)[0]
        session = create_interview_session(
            self.connection,
            profile_id=profile["profile_id"],
            title="可删除访谈",
        )
        validated = validate_interview_output(
            {
                "answer": "创新接受度和价格敏感度会影响我的选择。",
                "decision_label": "adopt",
                "behavior_probability": 0.61,
                "cited_traits": ["innovation_adoption", "price_sensitivity"],
                "new_memories": [
                    {
                        "memory_type": "preference",
                        "content": "愿意先体验再决定",
                        "confidence": 0.7,
                    }
                ],
                "state_updates": {"interest": 0.65},
            },
            interview_context(self.connection, session["session_id"], "愿意体验吗"),
        )
        persist_interview_turn(
            self.connection,
            session_id=session["session_id"],
            question="愿意体验吗",
            validated_output=validated,
            model_name="fixture",
        )

        result = delete_interview_session_history(self.connection, session["session_id"])

        self.assertEqual(result["deleted_messages"], 2)
        self.assertEqual(result["deleted_memories"], 1)
        self.assertEqual(result["deleted_state_snapshots"], 1)
        self.assertIsNone(get_interview_session(self.connection, session["session_id"]))
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM agent_messages").fetchone()[0], 0)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM agent_memories").fetchone()[0], 0)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM active_agent_profiles").fetchone()[0], 1)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM synthetic_agents").fetchone()[0], 3)

    def test_critic_reclassifies_probability_and_rejects_foreign_memory(self) -> None:
        profile = self._activate(1)[0]
        session = create_interview_session(
            self.connection,
            profile_id=profile["profile_id"],
            title="Critic test",
        )
        context = interview_context(self.connection, session["session_id"], "你会购买吗")
        result = validate_interview_output(
            {
                "answer": "价格和创新程度都会影响我。",
                "decision_label": "adopt",
                "behavior_probability": 0.30,
                "cited_traits": ["price_sensitivity", "innovation_adoption"],
                "cited_memory_ids": ["memory-from-other-agent"],
                "state_updates": {"interest": 0.6, "age_group": 0.2},
            },
            context,
        )

        self.assertEqual(result["decision_label"], "reject")
        self.assertEqual(result["cited_memory_ids"], [])
        self.assertEqual(result["state_updates"], {"interest": 0.6})
        self.assertTrue(any("标签与概率" in warning for warning in result["warnings"]))

    def test_contradictory_memory_is_linked_only_within_the_same_profile(self) -> None:
        profile = self._activate(1)[0]
        session = create_interview_session(
            self.connection,
            profile_id=profile["profile_id"],
            title="记忆矛盾测试",
        )
        source_message = append_message(
            self.connection,
            session_id=session["session_id"],
            role="agent",
            content="我暂时不愿意订阅。",
        )
        old_memory = save_memory(
            self.connection,
            profile_id=profile["profile_id"],
            session_id=session["session_id"],
            source_message_id=source_message["message_id"],
            memory_type="historical_decision",
            content="暂时不愿意订阅",
        )
        context = interview_context(self.connection, session["session_id"], "现在愿意订阅吗")
        validated = validate_interview_output(
            {
                "answer": "结合创新接受度和价格敏感度，我现在愿意订阅。",
                "decision_label": "adopt",
                "behavior_probability": 0.65,
                "cited_traits": ["innovation_adoption", "price_sensitivity"],
                "new_memories": [
                    {
                        "memory_type": "historical_decision",
                        "content": "现在愿意订阅",
                        "confidence": 0.7,
                        "contradicts_memory_ids": [old_memory["memory_id"], "foreign-memory"],
                    }
                ],
            },
            context,
        )
        persisted = persist_interview_turn(
            self.connection,
            session_id=session["session_id"],
            question="现在愿意订阅吗",
            validated_output=validated,
            model_name="fixture",
        )

        self.assertEqual(len(persisted["memory_links"]), 1)
        self.assertEqual(persisted["memory_links"][0]["target_memory_id"], old_memory["memory_id"])
        status = self.connection.execute(
            "SELECT status FROM agent_memories WHERE memory_id = ?",
            (old_memory["memory_id"],),
        ).fetchone()[0]
        self.assertEqual(status, "contradicted")

    def test_group_research_uses_population_weights_not_vote_count(self) -> None:
        profiles = self._activate(3)
        run = create_group_research_run(
            self.connection,
            profile_ids=[profile["profile_id"] for profile in profiles],
            question="是否愿意购买？",
            name="加权测试",
            scenario="月费 29 元",
            model_name="fixture",
        )
        probabilities = [0.8, 0.4, 0.4]
        for profile, probability in zip(profiles, probabilities):
            save_group_member_result(
                self.connection,
                research_run_id=run["research_run_id"],
                profile_id=profile["profile_id"],
                session_id=None,
                response_message_id=None,
                result={
                    "behavior_probability": probability,
                    "cited_traits": ["price_sensitivity"],
                },
            )
        aggregated = aggregate_group_research(self.connection, run["research_run_id"])
        members = aggregated["result"]["members"]
        expected = sum(
            member["represented_weight"] * probability
            for member, probability in zip(members, probabilities)
        ) / sum(member["represented_weight"] for member in members)

        self.assertAlmostEqual(aggregated["result"]["weighted_probability"], expected, places=4)
        self.assertEqual(aggregated["result"]["method_note"], "按每个虚拟人代表的人口权重汇总，不按虚拟人简单票数计算。")
        report_section = build_virtual_human_report_section(self.connection, "cohort-vh")
        self.assertIn("虚拟人观点与访谈证据", report_section)
        self.assertIn("探索性模拟证据", report_section)
        self.assertIn("直接代表人口权重", report_section)

    def test_deleting_group_research_removes_member_sessions_only(self) -> None:
        profiles = self._activate(2)
        run = create_group_research_run(
            self.connection,
            profile_ids=[profile["profile_id"] for profile in profiles],
            question="是否愿意购买？",
            name="可删除多人调研",
            scenario="月费 29 元",
            model_name="fixture",
        )
        for profile in profiles:
            session = create_interview_session(
                self.connection,
                profile_id=profile["profile_id"],
                title=f"成员访谈 {profile['display_name']}",
            )
            message = append_message(
                self.connection,
                session_id=session["session_id"],
                role="agent",
                content="这是调研回答。",
            )
            save_memory(
                self.connection,
                profile_id=profile["profile_id"],
                session_id=session["session_id"],
                source_message_id=message["message_id"],
                memory_type="interview_finding",
                content=f"{profile['display_name']}的调研结论",
            )
            save_group_member_result(
                self.connection,
                research_run_id=run["research_run_id"],
                profile_id=profile["profile_id"],
                session_id=session["session_id"],
                response_message_id=message["message_id"],
                result={"behavior_probability": 0.5, "cited_traits": []},
            )
        aggregate_group_research(self.connection, run["research_run_id"])

        result = delete_group_research_history(self.connection, run["research_run_id"])

        self.assertEqual(result["deleted_sessions"], 2)
        self.assertEqual(result["deleted_messages"], 2)
        self.assertEqual(result["deleted_memories"], 2)
        self.assertIsNone(get_group_research_run(self.connection, run["research_run_id"]))
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM agent_interview_sessions").fetchone()[0], 0)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM active_agent_profiles").fetchone()[0], 2)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM synthetic_agents").fetchone()[0], 3)

    def test_interview_and_continuous_context_are_linked_with_simulated_evidence_labels(self) -> None:
        profile = self._activate(1)[0]
        session = create_interview_session(
            self.connection,
            profile_id=profile["profile_id"],
            title="连续状态访谈",
        )
        message = append_message(
            self.connection,
            session_id=session["session_id"],
            role="agent",
            content="我会比较长期价格。",
        )
        save_memory(
            self.connection,
            profile_id=profile["profile_id"],
            session_id=session["session_id"],
            source_message_id=message["message_id"],
            memory_type="concern",
            content="关注优惠结束后的正常价格",
        )
        self.connection.execute(
            "INSERT INTO simulation_runs VALUES ('sim-vh', 'cohort-vh', 'fixture', 'v1', '{}', '2026-08-02', NULL, NULL, NULL, NULL)"
        )
        self.connection.execute(
            """
            INSERT INTO behavior_journey_runs VALUES (
                'journey-vh', 'sim-vh', 'cohort-vh', 1, 'v1', 'purchase',
                '["awareness", "purchase"]', '{}', '2026-08-02', '2026-08-02'
            )
            """
        )
        self.connection.execute(
            """
            INSERT INTO continuous_simulations VALUES (
                'continuous-vh', '连续测试', 'cohort-vh', 'active', 1,
                'seed', 'generic', NULL, '{}', '2026-08-02', '2026-08-02', NULL
            )
            """
        )
        self.connection.execute(
            """
            INSERT INTO continuous_periods VALUES (
                'period-vh', 'continuous-vh', 1, 'sim-vh', 'journey-vh',
                NULL, NULL, NULL, '2026-08-02', 0, 'fingerprint-vh',
                '{}', '{}', '2026-08-02'
            )
            """
        )
        self.connection.execute(
            """
            INSERT INTO persona_state_snapshots VALUES (
                'snapshot-vh', 'continuous-vh', 'period-vh', ?, ?,
                '{"awareness": 0.8, "purchase": 0.42}',
                '{"purchase": 0.42}', '{}', '{}', '2026-08-02'
            )
            """,
            (profile["persona_id"], profile["represented_weight"]),
        )
        self.connection.commit()

        context = interview_context(
            self.connection,
            session["session_id"],
            "优惠结束后会购买吗",
        )
        runtime = runtime_context_for_personas(
            self.connection,
            [profile["persona_id"]],
        )[profile["persona_id"]]

        self.assertEqual(context["continuous_state"]["period_number"], 1)
        self.assertEqual(context["continuous_state"]["evidence_status"], "synthetic_simulation")
        self.assertEqual(runtime["evidence_status"], "simulated_interview")
        self.assertEqual(runtime["memories"][0]["content"], "关注优惠结束后的正常价格")

    def test_natural_answer_hides_trait_numbers_and_probability(self) -> None:
        self.assertTrue(
            is_natural_interview_answer(
                "我会先看它能不能减少日常整理资料的时间，再决定是否长期订阅。"
            )
        )
        self.assertFalse(
            is_natural_interview_answer(
                "我的创新接受度是0.84，所以购买概率是62%。"
            )
        )
        self.assertFalse(
            is_natural_interview_answer(
                "对于“AI个人财务助手”，我处于职业起步阶段。在这个前提下，我不会马上答应，"
                "得先看到更具体的价值和使用边界。我之前提到过愿意试用，这也会影响现在的判断。"
            )
        )
        self.assertTrue(
            is_natural_interview_answer(
                "我会想先试一下。平时忙起来以后，记账这件事很容易被我往后放；"
                "如果它真能把支出整理清楚，确实能省点时间。不过账单授权范围和删除方式要先说清楚，"
                "我会跑完一次免费体验再决定要不要长期用。"
            )
        )

    def test_repeated_answer_and_unsupported_experience_are_flagged(self) -> None:
        previous = "我最在意数据授权范围，会先确认它到底收集哪些信息，再考虑试用。"
        repeated = "我最在意数据授权范围，我会先确认它收集哪些信息，然后再考虑试用。"
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {"occupation": "普通企业职员"},
                "immutable_facts": {"age_group": "25-34"},
            },
            "recent_messages": [{"role": "agent", "content": previous}],
            "relevant_memories": [],
        }
        validated = validate_interview_output(
            {
                "answer": repeated,
                "behavior_probability": 0.52,
                "decision_label": "uncertain",
                "cited_traits": ["privacy_concern", "risk_aversion"],
            },
            context,
        )

        self.assertGreaterEqual(interview_answer_similarity(repeated, previous), 0.72)
        self.assertGreaterEqual(validated["max_recent_answer_similarity"], 0.72)
        self.assertTrue(any("过于相似" in warning for warning in validated["warnings"]))
        self.assertTrue(
            unsupported_personal_experience("我之前试过类似产品。", context)
        )
        self.assertTrue(validated["experience_grounded"])

    def test_first_turn_depth_requires_a_concrete_conversational_arc(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {"occupation": "社区服务人员"},
                "immutable_facts": {"age_group": "25-34"},
            },
            "question": "你愿意试用并在满意后付费吗？最在意什么，什么情况会改变你的决定？",
            "recent_messages": [],
            "relevant_memories": [],
        }
        short = validate_interview_output(
            {
                "answer": "我愿意先试试，不过隐私规则和长期价格要说清楚，体验满意后再决定。",
                "behavior_probability": 0.58,
                "decision_label": "adopt",
                "cited_traits": ["privacy_concern", "price_sensitivity"],
            },
            context,
        )
        detailed = validate_interview_output(
            {
                "answer": (
                    "我会想先试试，但不会直接长期付费。平时工作一忙，账单整理很容易被往后放，"
                    "如果它真能把支出分类、异常提醒和还款时间整理清楚，确实能省掉不少反复核对的时间。"
                    "不过我最担心的是授权范围，尤其是哪些记录会被读取、数据保存多久、能不能彻底删除。"
                    "价格也不能只看试用期便宜，恢复原价后如果每个月带来的帮助不明显，我就不会续费。"
                    "所以我会先跑完一次完整体验，确认它既省事又能把数据边界说清楚，再决定要不要留下。"
                ),
                "behavior_probability": 0.58,
                "decision_label": "adopt",
                "cited_traits": ["privacy_concern", "price_sensitivity"],
                "cited_background_fields": ["occupation"],
            },
            context,
        )

        self.assertFalse(short["conversation_depth_sufficient"])
        self.assertTrue(any("回答过短" in warning for warning in short["warnings"]))
        self.assertTrue(detailed["conversation_depth_sufficient"])

    def test_personal_experience_requires_a_supporting_memory(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "recent_messages": [],
            "relevant_memories": [],
        }
        output = {
            "answer": "我之前试过类似工具，但提醒太多，很快就停用了。",
            "behavior_probability": 0.4,
            "decision_label": "reject",
            "cited_traits": ["innovation_adoption", "risk_aversion"],
        }
        blocked = validate_interview_output(output, context)
        context["relevant_memories"] = [
            {"memory_id": "memory-0", "memory_type": "preference", "content": "倾向先试用"}
        ]
        preference_only = validate_interview_output(output, context)
        generic_past_claim = validate_interview_output(
            {**output, "answer": "我以前总觉得自己花得不多，月底才发现超支。"},
            context,
        )
        referenced_preference = validate_interview_output(
            {**output, "answer": "我之前提到过自己倾向先试用，这次也会先看清授权范围。"},
            context,
        )
        context["relevant_memories"] = [
            {"memory_id": "memory-1", "memory_type": "product_experience", "content": "试过类似工具"}
        ]
        supported = validate_interview_output(output, context)
        context["relevant_memories"] = []
        invented_routine = validate_interview_output(
            {
                **output,
                "answer": (
                    "最近在三水区社区服务中心做志愿者，经常要跑商户跑账，"
                    "有时候月底才发现漏了水电费。"
                ),
            },
            context,
        )
        invented_work_details = validate_interview_output(
            {
                **output,
                "answer": (
                    "如果忙起来，比如周末要赶写社区服务报告，这款助手能帮我省下两小时。"
                    "我最近在佛山做社区服务，也经常因为临时任务临时花钱。"
                ),
            },
            context,
        )

        self.assertFalse(blocked["experience_grounded"])
        self.assertFalse(preference_only["experience_grounded"])
        self.assertFalse(generic_past_claim["experience_grounded"])
        self.assertTrue(referenced_preference["experience_grounded"])
        self.assertTrue(any("不存在的个人经历" in warning for warning in blocked["warnings"]))
        self.assertTrue(supported["experience_grounded"])
        self.assertFalse(invented_routine["experience_grounded"])
        self.assertFalse(invented_work_details["experience_grounded"])


if __name__ == "__main__":
    unittest.main()
