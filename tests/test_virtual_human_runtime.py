import json
import sqlite3
import unittest

from population_db import init_database, select_representative_agents
from virtual_human_runtime import (
    VIRTUAL_HUMAN_MIGRATION_ID,
    activate_profiles,
    aggregate_group_research,
    append_message,
    create_group_research_run,
    create_interview_session,
    get_interview_session,
    init_virtual_human_schema,
    interview_context,
    list_profiles,
    relevant_memories,
    save_group_member_result,
    save_memory,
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
        self.assertEqual(self.connection.execute("PRAGMA user_version").fetchone()[0], 8)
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


if __name__ == "__main__":
    unittest.main()
