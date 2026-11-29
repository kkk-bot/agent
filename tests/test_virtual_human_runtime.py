import json
import sqlite3
import unittest
from unittest.mock import patch

import virtual_human_runtime as runtime

from population_db import DATABASE_SCHEMA_VERSION

from population_db import init_database, select_representative_agents
from virtual_human_runtime import (
    VIRTUAL_HUMAN_MIGRATION_ID,
    VIRTUAL_HUMAN_VOICE_VERSION,
    activate_profiles,
    aggregate_group_research,
    append_message,
    build_interview_fact_plan,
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
    internal_repeated_sentence_indexes,
    interview_product_anchors,
    interview_product_specificity,
    interview_scenario_contract,
    is_natural_interview_answer,
    list_profiles,
    persona_voice_fingerprint,
    persist_interview_turn,
    relevant_memories,
    runtime_context_for_personas,
    save_group_member_result,
    save_memory,
    unsupported_personal_experience,
    unsupported_personal_experience_sentences,
    unsupported_scenario_detail_sentences,
    unnatural_expression_issues,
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

    def test_turn_rolls_back_every_write_when_any_stage_fails(self) -> None:
        profile = self._activate(1)[0]
        session = create_interview_session(self.connection, profile_id=profile["profile_id"], title="原子保存")
        source = append_message(self.connection, session_id=session["session_id"], role="agent", content="旧回答")
        old_memory = save_memory(
            self.connection, profile_id=profile["profile_id"], session_id=session["session_id"],
            source_message_id=source["message_id"], memory_type="concern", content="旧顾虑", confidence=0.4,
        )
        validated = {
            "answer": "测试回答", "behavior_probability": 0.6, "state_updates": {"interest": 0.6},
            "warnings": ["测试复核提示"],
            "new_memories": [
                {"memory_type": "concern", "content": "旧顾虑", "confidence": 0.8},
                {"memory_type": "preference", "content": "新偏好", "confidence": 0.7,
                 "contradicts_memory_ids": [old_memory["memory_id"]]},
            ],
        }
        tables = ("agent_messages", "agent_memories", "agent_memory_links", "agent_runtime_state_snapshots", "agent_interview_sessions")

        def snapshot():
            return {table: [tuple(row) for row in self.connection.execute(f"SELECT * FROM {table} ORDER BY rowid")]
                    for table in tables}

        before = snapshot()
        # Each injected failure happens after the helper wrote its records, so
        # this covers rollback of messages, duplicate memory updates, links,
        # contradicted memory status, runtime state and the final Critic message.
        for name, role in (("append_message", "agent"), ("save_memory", None),
                           ("link_memories", None), ("save_runtime_state", None),
                           ("append_message", "critic")):
            with self.subTest(helper=name, role=role):
                original = getattr(runtime, name)

                def fail_after_write(*args, **kwargs):
                    result = original(*args, **kwargs)
                    if role is None or kwargs.get("role") == role:
                        raise RuntimeError("simulated persistence failure")
                    return result

                with patch(f"virtual_human_runtime.{name}", side_effect=fail_after_write):
                    with self.assertRaises(RuntimeError):
                        persist_interview_turn(self.connection, session_id=session["session_id"],
                                               question="测试问题", validated_output=validated, model_name="fixture")
                self.assertEqual(snapshot(), before)
                self.assertFalse(self.connection.in_transaction)

        result = persist_interview_turn(self.connection, session_id=session["session_id"],
                                        question="测试问题", validated_output=validated, model_name="fixture")
        self.assertEqual([m["role"] for m in result["session"]["messages"]], ["agent", "user", "agent", "critic"])
        self.assertEqual(self.connection.execute("SELECT status FROM agent_memories WHERE memory_id = ?",
                                                (old_memory["memory_id"],)).fetchone()[0], "contradicted")
        self.assertFalse(self.connection.in_transaction)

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
            memory_type="preference",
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
                        "memory_type": "preference",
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

    def test_persona_voice_fingerprint_is_stable_and_profile_specific(self) -> None:
        first_profile = {
            "profile_id": "profile_direct",
            "traits": TRAITS,
            "background": {"occupation": "社区服务人员"},
        }
        second_profile = {
            "profile_id": "profile_cautious",
            "traits": {**TRAITS, "privacy_concern": 0.82},
            "background": {"occupation": "技术支持人员"},
        }

        first = persona_voice_fingerprint(first_profile)
        repeated = persona_voice_fingerprint(first_profile)
        second = persona_voice_fingerprint(second_profile)

        self.assertEqual(first, repeated)
        self.assertEqual(first["version"], VIRTUAL_HUMAN_VOICE_VERSION)
        self.assertNotEqual(first["fingerprint_id"], second["fingerprint_id"])
        self.assertIn("opening_rule", first)
        self.assertIn("cadence_rule", first)
        self.assertEqual(len(first["avoid_phrases"]), 4)

        validated = validate_interview_output(
            {
                "answer": "我会先看交易记录的读取范围，再决定是否继续使用这个财务助手。",
                "behavior_probability": 0.5,
            },
            {
                "profile": first_profile,
                "question": "你会用这个财务助手吗？",
                "scenario": "财务助手读取交易记录并提醒异常支出。",
                "recent_messages": [{"role": "agent", "content": "我还在考虑。"}],
                "relevant_memories": [],
            },
        )
        self.assertEqual(validated["voice_fingerprint_id"], first["fingerprint_id"])
        self.assertEqual(validated["voice_archetype"], first["archetype"])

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
        self.assertTrue(detailed["human_narrative_sufficient"])

    def test_long_human_narrative_can_stay_grounded_without_invented_history(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {"occupation": "社区服务人员"},
                "immutable_facts": {"age_group": "25-34"},
            },
            "question": "价格从29元涨到35元后，你还会继续用吗？",
            "scenario": (
                "AI财务助手读取用户授权的交易记录，提供预算和异常支出提醒，"
                "月费从29元调整为35元，可免费试用。"
            ),
            "recent_messages": [],
            "relevant_memories": [],
        }
        answer = (
            "说实话，我对这个财务助手还是挺心动的。"
            "我现在做社区服务工作，所以会特别看重它能不能把交易记录和异常支出提醒整理清楚。"
            "如果工作安排忙起来，它能及时把需要注意的消费标出来，我会觉得确实省事。"
            "但价格从29元涨到35元，我心里也会打鼓，毕竟这是每个月都要付的长期费用。"
            "35元本身不是完全不能接受，我更怕功能没变化，费用却一点点往上涨。"
            "另外，交易记录会保存多久、是否用于其他用途，也得提前说清楚。"
            "所以我会先用免费版跑一次完整体验，再决定这35元到底值不值得长期付。"
        )

        validated = validate_interview_output(
            {
                "answer": answer,
                "behavior_probability": 0.55,
                "cited_traits": ["price_sensitivity", "privacy_concern"],
                "cited_background_fields": ["occupation"],
            },
            context,
        )

        self.assertTrue(validated["human_narrative_sufficient"])
        self.assertGreaterEqual(validated["narrative_sentence_count"], 7)
        self.assertTrue(validated["product_specificity_sufficient"])
        self.assertTrue(validated["experience_grounded"])

    def test_internal_duplicate_sentence_is_flagged_for_local_repair(self) -> None:
        repeated = (
            "说实话，我对这个财务助手还是挺心动的。"
            "说实话，我对这个财务助手还是挺心动的。"
            "交易记录怎么使用需要先说清楚。"
        )
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "question": "你会使用吗？",
            "scenario": "AI财务助手读取交易记录并提醒异常支出。",
            "recent_messages": [{"role": "agent", "content": "你可以先试试。"}],
            "relevant_memories": [],
        }

        validated = validate_interview_output(
            {"answer": repeated, "behavior_probability": 0.5},
            context,
        )

        self.assertEqual(internal_repeated_sentence_indexes(repeated), [1])
        self.assertFalse(validated["internal_repetition_free"])
        self.assertEqual(validated["repeated_sentence_indexes"], [1])
        self.assertTrue(any("内部出现重复句" in item for item in validated["warnings"]))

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
            {
                "memory_id": "memory-0",
                "memory_type": "preference",
                "content": "自己倾向先试用，这次也会先看清授权范围",
            }
        ]
        preference_only = validate_interview_output(output, context)
        generic_past_claim = validate_interview_output(
            {**output, "answer": "我以前总觉得自己花得不多，月底才发现超支。"},
            context,
        )
        referenced_preference = validate_interview_output(
            {
                **output,
                "answer": "我之前提到过自己倾向先试用，这次也会先看清授权范围。",
                "cited_memory_ids": ["memory-0"],
            },
            context,
        )
        context["relevant_memories"] = [
            {
                "memory_id": "memory-1",
                "memory_type": "product_experience",
                "content": "试过类似工具，但后来觉得提醒太多就停用了",
            }
        ]
        supported_without_citation = validate_interview_output(output, context)
        supported = validate_interview_output(
            {**output, "cited_memory_ids": ["memory-1"]},
            context,
        )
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
        self.assertFalse(supported_without_citation["experience_grounded"])
        self.assertEqual(
            supported_without_citation["grounding_issues"][0]["reason"],
            "supporting_memory_not_cited",
        )
        self.assertTrue(supported["experience_grounded"])
        self.assertFalse(invented_routine["experience_grounded"])
        self.assertFalse(invented_work_details["experience_grounded"])

    def test_fact_plan_and_sentence_grounding_enforce_evidence_boundaries(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {
                    "occupation": "社区服务人员",
                    "family_context": "处于求学或职业起步阶段，生活安排变化较快",
                },
                "immutable_facts": {"age_group": "25-34", "province": "福建省"},
            },
            "recent_messages": [],
            "relevant_memories": [
                {
                    "memory_id": "fitness-memory",
                    "memory_type": "product_experience",
                    "content": "试过健身App记录跑步",
                    "status": "active",
                },
                {
                    "memory_id": "old-finance-memory",
                    "memory_type": "product_experience",
                    "content": "以前订阅过财务软件",
                    "status": "contradicted",
                },
            ],
        }
        plan = build_interview_fact_plan(context, "AI财务助手每月29元")
        allowed = set(plan["allowed_fact_ids"])

        self.assertIn("identity.age_group", allowed)
        self.assertIn("background.occupation", allowed)
        self.assertIn("trait.privacy_concern", allowed)
        self.assertIn("memory.fitness-memory", allowed)
        self.assertNotIn("memory.old-finance-memory", allowed)
        self.assertIn("scenario.current", allowed)
        occupation = next(
            item for item in plan["entries"] if item["fact_id"] == "background.occupation"
        )
        self.assertIn("不得推断单位", occupation["allowed_use"])
        family_context = next(
            item for item in plan["entries"] if item["fact_id"] == "background.family_context"
        )
        self.assertEqual(family_context["grounding_role"], "influence_only")

        safe_answers = (
            "我没用过类似产品，所以想先试用。",
            "如果它每天能省半小时，我才会付费。",
            "至少每周省下两小时我才觉得值得。",
        )
        for answer in safe_answers:
            self.assertEqual(
                unsupported_personal_experience_sentences(answer, context),
                [],
                answer,
            )

        unsafe_answers = (
            "我上个月用它省了两小时。",
            "如果忙起来，比如周末要赶写社区服务报告，这款助手能帮我省下两小时。",
            "我最近在佛山做社区服务，也经常因为临时任务临时花钱。",
            "我以前订阅过财务软件。",
            "我一直在用同类工具，去年还花了一千元订阅。",
            "我用这个软件已经三年了。",
            "我买了同类产品，后来退掉了。",
            "我订阅了另一个服务。",
            "我还在大学读书，所以预算不多。",
            "我目前在佛山上大学，生活节奏快，常常被各种临时任务打乱。",
            "我自己还在求学阶段，生活安排不稳定。",
            "它能减少我每天无效操作的时间。",
            "我平时在社区服务时，会接很多临时任务，时间碎片化。",
            "毕竟我是个在佛山做社区服务的年轻人，每天要和不同的人打交道。",
            "我目前是社区服务人员，平时时间紧张，最关心能不能省时间。",
            "我在佛山做社区服务，平时时间紧，想省下无效时间。",
            "对一个刚毕业、在佛山做社区服务的年轻人来说，这确实能帮上忙。",
            "我平时也常担心钱花得不明不白，尤其是月底一算账就头疼。",
            "我清楚记得，之前就担心授权后数据会被用在其他地方。",
            "这个功能能减少我每天在信息里找东西的时间，我的工作节奏很快。",
        )
        for answer in unsafe_answers:
            issues = unsupported_personal_experience_sentences(answer, context)
            self.assertTrue(issues, answer)
            self.assertIn("sentence_index", issues[0])
            self.assertIn("claim_type", issues[0])
            self.assertIn("matched_memory_ids", issues[0])

    def test_body_identity_conflict_and_generated_experience_memories_are_blocked(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {
                    "age_group": "25-34",
                    "province": "福建省",
                    "gender": "female",
                },
            },
            "question": "你多大？",
            "recent_messages": [],
            "relevant_memories": [],
        }
        validated = validate_interview_output(
            {
                "answer": "我是42岁的广东人。我是男性，会先看看产品是否适合自己。",
                "behavior_probability": 0.5,
                "cited_traits": ["risk_aversion", "innovation_adoption"],
                "new_memories": [
                    {"memory_type": "product_experience", "content": "用过类似产品"},
                    {"memory_type": "life_event", "content": "刚刚换了工作"},
                    {"memory_type": "historical_decision", "content": "以前订阅过财务软件"},
                    {"memory_type": "preference", "content": "倾向先试用"},
                ],
            },
            context,
        )

        self.assertFalse(validated["identity_consistent"])
        self.assertFalse(validated["experience_grounded"])
        self.assertEqual(
            {item["field"] for item in validated["grounding_issues"]},
            {"age_group", "province", "gender"},
        )
        self.assertEqual(
            [item["memory_type"] for item in validated["new_memories"]],
            ["preference"],
        )
        self.assertTrue(any("不会写入长期记忆" in item for item in validated["warnings"]))

    def test_short_memory_cannot_certify_extra_invented_consequences(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "recent_messages": [],
            "relevant_memories": [
                {
                    "memory_id": "memory-short",
                    "memory_type": "product_experience",
                    "content": "试过类似工具",
                    "status": "active",
                }
            ],
        }
        output = {
            "answer": "我之前试过类似工具，还因此损失了一万元并被公司处分。",
            "behavior_probability": 0.3,
            "cited_traits": ["risk_aversion", "privacy_concern"],
            "cited_memory_ids": ["memory-short"],
        }

        validated = validate_interview_output(output, context)

        self.assertFalse(validated["experience_grounded"])
        self.assertEqual(validated["grounding_issues"][0]["matched_memory_ids"], [])

    def test_explicit_follow_up_can_reference_the_seeded_previous_turn(self) -> None:
        previous = "我对功能有兴趣，但长期价格和数据怎么处理还没说清楚。"
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "question": "刚才你还在犹豫，最想确认什么？",
            "recent_messages": [
                {"role": "user", "content": "你目前怎么看？"},
                {"role": "agent", "content": previous},
            ],
            "relevant_memories": [],
        }
        validated = validate_interview_output(
            {
                "answer": (
                    "我之前提到过长期价格和数据处理还没说清楚。"
                    "现在最想先确认的是停用后能不能彻底删除数据，规则清楚我才会继续试用。"
                    "如果备份也能一起清理，我会更放心。"
                ),
                "behavior_probability": 0.5,
                "cited_traits": ["privacy_concern", "price_sensitivity"],
            },
            context,
        )

        self.assertTrue(validated["experience_grounded"])
        self.assertTrue(validated["turn_length_appropriate"])

    def test_product_specificity_rejects_generic_privacy_template(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "question": "你现在最想先确认什么？",
            "scenario": (
                "AI求职面试教练读取用户主动提交的简历和招聘信息，保存语音和面试记录，"
                "默认保留30天，用户可以删除。"
            ),
            "recent_messages": [
                {"role": "agent", "content": "我有兴趣，但还要先看隐私规则。"}
            ],
            "relevant_memories": [],
        }
        generic = (
            "我现在最想先确认的是数据边界：具体读取什么、保存多久，以及停用后能不能彻底删除。"
            "这些规则能用清楚、可核验的方式说明，我才会继续试用。"
        )
        specific = (
            "我最想先确认简历、语音和面试记录分别会保存多久，停用后是否都能删除。"
            "这些规则说清楚，我才会继续试用。"
        )

        self.assertIn("简历", interview_product_anchors(context))
        self.assertFalse(interview_product_specificity(generic, context)[0])
        self.assertTrue(interview_product_specificity(specific, context)[0])
        generic_result = validate_interview_output(
            {"answer": generic, "behavior_probability": 0.5},
            context,
        )
        specific_result = validate_interview_output(
            {"answer": specific, "behavior_probability": 0.5},
            context,
        )
        unsupported_trial_duration = validate_interview_output(
            {
                "answer": specific + "我会先试用一个月，再决定是否继续。",
                "behavior_probability": 0.5,
            },
            context,
        )
        self.assertFalse(generic_result["product_specificity_sufficient"])
        self.assertTrue(
            any("缺少当前产品" in warning for warning in generic_result["warnings"])
        )
        self.assertTrue(specific_result["product_specificity_sufficient"])
        self.assertFalse(unsupported_trial_duration["experience_grounded"])
        self.assertTrue(
            any(
                issue["reason"] == "unsupported_scenario_detail"
                for issue in unsupported_trial_duration["grounding_issues"]
            )
        )
        declared_duration_context = {
            **context,
            "question": "如果给你14天免费试用，你会怎么判断它有没有用？",
        }
        declared_duration = validate_interview_output(
            {
                "answer": specific + "我会先试用14天，再决定是否继续。",
                "behavior_probability": 0.5,
            },
            declared_duration_context,
        )
        self.assertFalse(
            any(
                issue["reason"] == "unsupported_scenario_detail"
                for issue in declared_duration["grounding_issues"]
            )
        )

    def test_scenario_boundary_rejects_invented_price_trial_and_data_use(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "question": "读取账单和消费记录时，你愿意授权吗？",
            "scenario": "AI财务助手读取交易记录，提供预算和异常支出提醒。",
            "recent_messages": [],
            "relevant_memories": [],
        }
        answer = (
            "每月29元不算贵。"
            "我会先完成产品明确提供的免费试用。"
            "这些交易记录会被用于第三方营销。"
        )

        contract = interview_scenario_contract(context)
        issues = unsupported_scenario_detail_sentences(answer, context)
        validated = validate_interview_output(
            {"answer": answer, "behavior_probability": 0.5},
            context,
        )

        self.assertEqual(contract["currency_amounts"], [])
        self.assertFalse(contract["pricing_mentioned"])
        self.assertFalse(contract["trial_offered"])
        self.assertEqual(
            {issue["reason"] for issue in issues},
            {
                "unsupported_scenario_amount",
                "unsupported_trial_offer",
                "unsupported_data_use_claim",
            },
        )
        self.assertFalse(validated["scenario_boundary_sufficient"])
        self.assertEqual(validated["unsupported_scenario_detail_count"], 3)
        self.assertFalse(validated["experience_grounded"])

    def test_scenario_boundary_allows_questions_and_declared_terms(self) -> None:
        conditional_context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "question": "你还需要确认什么？",
            "scenario": "AI财务助手读取交易记录并提供异常支出提醒。",
            "recent_messages": [],
            "relevant_memories": [],
        }
        conditional_answer = (
            "如果能先试用，我会观察提醒是否准确。"
            "交易记录会不会用于第三方营销，也必须先说清楚。"
        )
        declared_context = {
            **conditional_context,
            "scenario": (
                "AI财务助手每月35元，提供免费试用；交易记录不会用于第三方营销。"
            ),
        }
        declared_answer = (
            "每月35元需要认真比较。"
            "我会参加产品提供的免费试用，也会核对交易记录不会用于第三方营销。"
        )

        self.assertEqual(
            unsupported_scenario_detail_sentences(
                conditional_answer,
                conditional_context,
            ),
            [],
        )
        declared = validate_interview_output(
            {"answer": declared_answer, "behavior_probability": 0.5},
            declared_context,
        )
        self.assertTrue(declared["scenario_boundary_sufficient"])

    def test_scenario_boundary_rejects_undeclared_financial_data_scope(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {},
                "immutable_facts": {},
            },
            "question": "这款产品对你最实际的价值是什么？你会订阅吗？",
            "scenario": "AI效率助手可整理资料、生成摘要和待办，每月29元。",
            "recent_messages": [],
            "relevant_memories": [],
        }
        answer = (
            "摘要和待办能帮我减少重复整理，"
            "但我不愿授权读取交易记录，数据边界必须明确。"
        )

        issues = unsupported_scenario_detail_sentences(answer, context)
        validated = validate_interview_output(
            {"answer": answer, "behavior_probability": 0.5},
            context,
        )

        self.assertEqual(
            [issue["reason"] for issue in issues],
            ["unsupported_product_capability"],
        )
        self.assertEqual(issues[0]["actual"], ["交易记录"])
        self.assertFalse(validated["scenario_boundary_sufficient"])
        self.assertFalse(validated["experience_grounded"])

        bank_card_issues = unsupported_scenario_detail_sentences(
            "摘要有帮助，但我不会绑定银行卡。",
            context,
        )
        self.assertEqual(bank_card_issues[0]["actual"], ["银行卡"])

        declared_context = {
            **context,
            "question": "读取账单和消费记录时，你愿意授权吗？",
        }
        self.assertEqual(
            unsupported_scenario_detail_sentences(answer, declared_context),
            [],
        )

    def test_expression_audit_flags_profile_recitation_and_implausible_recipient(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {"occupation": "灵活就业者"},
                "immutable_facts": {
                    "age_group": "18-24",
                    "province": "广东省",
                },
            },
            "question": "读取交易记录时，你愿意授权吗？",
            "scenario": "AI财务助手读取交易记录并提醒异常支出。",
            "recent_messages": [],
            "relevant_memories": [],
        }
        answer = (
            "我作为18到24岁年轻人，在广东佛山生活。"
            "我担心交易记录最后被卖给我家人。"
            "这个功能符合我控制长期支出的目标。"
        )

        issues = unnatural_expression_issues(answer, context)
        validated = validate_interview_output(
            {"answer": answer, "behavior_probability": 0.5},
            context,
        )

        self.assertEqual(
            {issue["reason"] for issue in issues},
            {
                "demographic_profile_recitation",
                "implausible_data_recipient",
                "profile_goal_recitation",
            },
        )
        self.assertFalse(validated["expression_natural"])
        self.assertFalse(validated["natural_answer"])

    def test_profile_fields_do_not_support_income_or_routine_inference(self) -> None:
        context = {
            "profile": {
                "traits": TRAITS,
                "background": {
                    "occupation": "灵活就业者",
                    "budget_context": "可自由支配预算有限",
                },
                "immutable_facts": {"age_group": "18-24"},
            },
            "question": "你愿意使用吗？",
            "scenario": "AI财务助手读取交易记录。",
            "recent_messages": [],
            "relevant_memories": [],
        }
        answer = (
            "我作为灵活就业者，平时时间紧，而且我的收入不太稳定。"
            "我做社区服务，每天忙，时间值钱。"
            "如果工具能减少整理步骤，我才会考虑。"
        )

        issues = unsupported_personal_experience_sentences(answer, context)

        self.assertTrue(issues)
        self.assertEqual(issues[0]["reason"], "specific_work_or_routine_claim")


if __name__ == "__main__":
    unittest.main()
