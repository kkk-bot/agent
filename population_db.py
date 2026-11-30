import csv
import hashlib
import json
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from baseline_model import (
    BASELINE_MODEL_VERSION,
    init_baseline_schema,
    resolve_baseline_model,
)
from behavior_journey import (
    calculate_rule_journey,
    init_behavior_journey_schema,
    list_stage_feedback,
    save_behavior_journey,
)
from continuous_simulation import init_continuous_simulation_schema
from conversation_quality import (
    CONVERSATION_QUALITY_SCHEMA_VERSION,
    init_conversation_quality_schema,
)
from evaluation_harness import init_evaluation_schema
from evidence_calibration import init_evidence_schema
from joint_traits import (
    JOINT_TRAIT_REFERENCE_YEAR,
    JOINT_TRAIT_NAMES,
    apply_joint_trait_model,
    get_active_joint_trait_model,
    init_joint_trait_schema,
    seed_joint_trait_model,
    weighted_residual_correlations,
    weighted_trait_statistics,
)
from market_data import (
    apply_market_context_to_profile,
    init_market_data_schema,
    market_context_for_report,
    resolve_market_context,
)
from model_benchmark import init_model_benchmark_schema
from observed_validation import (
    OBSERVED_VALIDATION_SCHEMA_VERSION,
    init_observed_validation_schema,
)
from scenario_builder import init_scenario_schema
from study_builder import init_study_schema
from virtual_human_runtime import init_virtual_human_schema


DATABASE_DIR = Path(os.getenv("SYNTHETIC_POPULATION_DATA_DIR", "database"))
DATABASE_FILE = Path(
    os.getenv("SYNTHETIC_POPULATION_DB", str(DATABASE_DIR / "population.db"))
).expanduser()
DATABASE_SCHEMA_VERSION = CONVERSATION_QUALITY_SCHEMA_VERSION
DEFAULT_COUNTRY = "China"
DIRECT_ADMIN_MUNICIPALITIES = {"北京市", "上海市", "天津市", "重庆市"}
AGE_GROUPS = ("0-14", "15-17", "18-24", "25-34", "35-44", "45-59", "60-64", "65+")
WORKING_AGE_SPLITS = {
    "15-17": 0.07,
    "18-24": 0.16,
    "25-34": 0.25,
    "35-44": 0.22,
    "45-59": 0.30,
}
GENDERS = ("female", "male")
EDUCATION_LEVELS = ("low", "middle", "high")
INCOME_BANDS = ("low", "middle", "high")
SAMPLING_CANDIDATE_LIMIT = 240
SAMPLING_CONVERGENCE_REPEATS = 30
SAMPLING_CONVERGENCE_MAX_CI_WIDTH = 0.05
ACTIVE_POPULATION_BASE_VERSION = "popbase_cn_2020_canonical_v1"
POPULATION_BASE_REFERENCE_YEAR = 2020
MIN_AGENTS_PER_POPULATION_CELL = 12
BEHAVIORAL_PERSONAS = (
    {
        "key": "explorer",
        "label": "探索尝鲜型",
        "weight_share": 0.35,
        "trait_deltas": {
            "innovation_adoption": 0.10,
            "price_sensitivity": -0.08,
            "privacy_concern": -0.06,
            "risk_aversion": -0.08,
            "trust_need": -0.04,
            "social_influence": 0.06,
        },
    },
    {
        "key": "pragmatist",
        "label": "务实权衡型",
        "weight_share": 0.40,
        "trait_deltas": {"price_sensitivity": 0.02, "risk_aversion": 0.01},
    },
    {
        "key": "cautious",
        "label": "谨慎信任型",
        "weight_share": 0.25,
        "trait_deltas": {
            "innovation_adoption": -0.14,
            "price_sensitivity": 0.08,
            "privacy_concern": 0.084,
            "risk_aversion": 0.096,
            "trust_need": 0.056,
            "social_influence": -0.084,
        },
    },
)
GLOBAL_BASELINE_PRIOR = {
    "value": 0.36,
    "confidence": 0.30,
    "source": "mvp_global_adoption_prior",
    "note": "MVP global prior; not yet estimated from an external adoption dataset.",
}
PRODUCT_CATEGORY_PRIORS = {
    "ai_learning": {"value": 0.40, "confidence": 0.42, "label": "AI 学习产品"},
    "ai_productivity": {"value": 0.42, "confidence": 0.40, "label": "AI 效率工具"},
    "consumer_subscription": {"value": 0.36, "confidence": 0.34, "label": "消费订阅产品"},
    "ecommerce": {"value": 0.45, "confidence": 0.36, "label": "电商消费产品"},
    "social_community": {"value": 0.43, "confidence": 0.34, "label": "社交社区产品"},
    "financial_service": {"value": 0.30, "confidence": 0.38, "label": "金融服务"},
    "health_service": {"value": 0.28, "confidence": 0.38, "label": "医疗健康服务"},
    "generic": {"value": 0.36, "confidence": 0.25, "label": "通用产品"},
}
AGE_BASELINE_ADJUSTMENTS = {
    "0-14": -0.04,
    "15-17": 0.01,
    "18-24": 0.03,
    "25-34": 0.025,
    "35-44": 0.01,
    "45-59": -0.015,
    "60-64": -0.03,
    "65+": -0.05,
}
EDUCATION_BASELINE_ADJUSTMENTS = {"low": -0.015, "middle": 0.0, "high": 0.015}
INCOME_BASELINE_ADJUSTMENTS = {"low": -0.02, "middle": 0.0, "high": 0.02}
URBAN_BASELINE_ADJUSTMENTS = {"rural": -0.01, "total": 0.0, "urban": 0.01}
ACTIVE_TRAIT_CALIBRATION_VERSION = "traitcal_wvs_china_2018_v1"
TRAIT_CALIBRATION_REFERENCE_YEAR = 2020
TRAIT_CALIBRATION_REFERENCE_MEANS = {
    "innovation_adoption": 0.543699,
    "privacy_concern": 0.572984,
    "trust_need": 0.541177,
}
TRAIT_SOURCE_CATALOG = (
    {
        "source_id": "wvs_china_2018_ihsn",
        "name": "World Values Survey Wave 7 - China 2018",
        "publisher": "World Values Survey Association / IHSN",
        "url": "https://datacatalog.ihsn.org/catalog/11561",
        "source_year": 2018,
        "geography": "China",
        "sample_size": 3036,
        "methodology": "National adult probability sample; public IHSN metadata frequencies used without microdata redistribution.",
        "license": "Free access with citation; WVS raw-data redistribution restrictions apply.",
        "access_type": "public_metadata",
        "commercial_use": "review_required",
        "redistributable": False,
        "representativeness": "national_probability_sample",
        "status": "active_aggregate_proxy",
        "citation": "Haerpfer et al. (2022), World Values Survey Wave 7, doi:10.14281/18241.20",
        "note": "Only public category frequencies and derived aggregate anchors are stored. No respondent microdata is bundled.",
    },
    {
        "source_id": "cfps_china_2018",
        "name": "China Family Panel Studies 2018",
        "publisher": "Institute of Social Science Survey, Peking University",
        "url": "https://www.isss.pku.edu.cn/cfps/en/",
        "source_year": 2018,
        "geography": "China",
        "sample_size": 37354,
        "methodology": "National longitudinal household survey; 15-item Big Five available for respondents aged 15+.",
        "license": "Registration and approval required; academic or policy research only; no profit-making use.",
        "access_type": "free_registration_approval",
        "commercial_use": "prohibited",
        "redistributable": False,
        "representativeness": "national_panel_sample",
        "status": "excluded_from_commercial_calibration",
        "citation": "China Family Panel Studies, Institute of Social Science Survey, Peking University.",
        "note": "Useful research benchmark for Chinese Big Five distributions, but not active in this client-facing prototype.",
    },
    {
        "source_id": "openpsych_ipip_ffm_2018",
        "name": "Open-Source Psychometrics IPIP Big Five Factor Markers",
        "publisher": "Open-Source Psychometrics Project",
        "url": "https://openpsychometrics.org/_rawdata/",
        "source_year": 2018,
        "geography": "Global online sample",
        "sample_size": 1015342,
        "methodology": "Anonymous self-selected online personality-test responses with 50 IPIP items.",
        "license": "Public download; production reuse terms require confirmation.",
        "access_type": "direct_download",
        "commercial_use": "review_required",
        "redistributable": False,
        "representativeness": "self_selected_online_sample",
        "status": "benchmark_only",
        "citation": "Open-Source Psychometrics Project, IPIP-FFM-data-8Nov2018.",
        "note": "Useful for scoring QA and distribution shape, not a China population norm.",
    },
    {
        "source_id": "gps_2012",
        "name": "Global Preferences Survey",
        "publisher": "University of Bonn",
        "url": "https://gps.econ.uni-bonn.de/downloads",
        "source_year": 2012,
        "geography": "76 countries including China",
        "sample_size": None,
        "methodology": "Risk, time and social preference survey linked to Gallup World Poll.",
        "license": "CC BY-NC-SA 4.0; non-profit and academic use only; third-party transfer restricted.",
        "access_type": "contact_form",
        "commercial_use": "prohibited",
        "redistributable": False,
        "representativeness": "cross_national_representative_sample",
        "status": "excluded_from_commercial_calibration",
        "citation": "Falk et al. (2018), Global evidence on economic preferences.",
        "note": "Strong research source for risk and trust, but legally unsuitable for the commercial Agent product.",
    },
    {
        "source_id": "mendeley_price_sensitivity_2021",
        "name": "Coo and Price",
        "publisher": "Mendeley Data",
        "url": "https://data.mendeley.com/datasets/kxp7x7p39b/1",
        "source_year": 2021,
        "geography": "Context-specific non-China sample",
        "sample_size": 272,
        "methodology": "Second-hand clothing consumer survey including price sensitivity.",
        "license": "CC BY 4.0",
        "access_type": "direct_download",
        "commercial_use": "allowed_with_attribution",
        "redistributable": True,
        "representativeness": "context_specific_sample",
        "status": "candidate_not_active",
        "citation": "Adu-Ansere (2021), Coo and Price, doi:10.17632/kxp7x7p39b.1",
        "note": "License is compatible, but geography and product context are not suitable for a China national anchor.",
    },
)
TRAIT_SOURCE_MEASUREMENTS = (
    {
        "measurement_id": "wvs2018_china_innovation_proxy",
        "source_id": "wvs_china_2018_ihsn",
        "trait_name": "innovation_adoption",
        "measurement_type": "proxy_composite",
        "raw_value": 0.841146,
        "raw_scale_min": 0.0,
        "raw_scale_max": 1.0,
        "normalized_value": 0.841146,
        "sample_size": 3036,
        "geography": "China",
        "segment": {"country": "China", "population": "adults"},
        "variables": {
            "Q158": {"mean": 8.668885, "direction": "positive"},
            "Q159": {"mean": 8.554149, "direction": "positive"},
            "Q162": {"mean": 2.582333, "direction": "reverse"},
            "Q163": {"mean": 8.640562, "direction": "positive"},
        },
        "normalization_method": "Mean each 1-10 item onto 0-1, reverse Q162, then average four items; unweighted public category frequencies.",
        "mapping_weight": 0.20,
        "confidence": 0.56,
        "status": "active",
        "note": "Science optimism is a proxy for willingness to adopt innovation, not a direct product-adoption measure.",
    },
    {
        "measurement_id": "wvs2018_china_privacy_proxy",
        "source_id": "wvs_china_2018_ihsn",
        "trait_name": "privacy_concern",
        "measurement_type": "proxy_composite",
        "raw_value": 0.399977,
        "raw_scale_min": 0.0,
        "raw_scale_max": 1.0,
        "normalized_value": 0.399977,
        "sample_size": 3036,
        "geography": "China",
        "segment": {"country": "China", "population": "adults"},
        "variables": {
            "Q196": {"mean": 1.817371, "direction": "opposition_is_high"},
            "Q197": {"mean": 2.298176, "direction": "opposition_is_high"},
            "Q198": {"mean": 2.484245, "direction": "opposition_is_high"},
        },
        "normalization_method": "Map each 1-4 surveillance-opposition item onto 0-1 and average; unweighted public category frequencies.",
        "mapping_weight": 0.20,
        "confidence": 0.50,
        "status": "active",
        "note": "Attitudes to government surveillance are a proxy and may not transfer directly to commercial-product privacy concern.",
    },
    {
        "measurement_id": "wvs2018_china_trust_need_proxy",
        "source_id": "wvs_china_2018_ihsn",
        "trait_name": "trust_need",
        "measurement_type": "inverse_proxy",
        "raw_value": 0.345630,
        "raw_scale_min": 0.0,
        "raw_scale_max": 1.0,
        "normalized_value": 0.345630,
        "sample_size": 3009,
        "geography": "China",
        "segment": {"country": "China", "population": "adults"},
        "variables": {"Q57": {"trusted": 1969, "careful": 1040}},
        "normalization_method": "Share selecting 'need to be very careful' among valid Q57 responses.",
        "mapping_weight": 0.20,
        "confidence": 0.48,
        "status": "active",
        "note": "General caution is an inverse trust proxy, not a direct need-for-product-assurance scale.",
    },
)
TRAIT_SOURCE_DEFINITIONS = {
    "risk_aversion": {
        "source_type": "rule_estimate",
        "inputs": ["age_group", "income_band"],
        "confidence": 0.46,
        "note": "Estimated from age and income proxies; not a direct psychological measurement.",
    },
    "price_sensitivity": {
        "source_type": "rule_estimate",
        "inputs": ["income_band", "urban_rural"],
        "confidence": 0.48,
        "note": "Estimated from income and urban/rural proxies.",
    },
    "privacy_concern": {
        "source_type": "survey_calibrated_proxy",
        "inputs": ["education_level", "gender", "WVS Q196-Q198 China 2018"],
        "confidence": 0.45,
        "note": "Demographic estimate conservatively shifted toward a public WVS China privacy proxy.",
    },
    "innovation_adoption": {
        "source_type": "survey_calibrated_proxy",
        "inputs": ["age_group", "education_level", "urban_rural", "WVS Q158-Q163 China 2018"],
        "confidence": 0.47,
        "note": "Demographic estimate conservatively shifted toward a public WVS China science-attitude proxy.",
    },
    "trust_need": {
        "source_type": "survey_calibrated_proxy",
        "inputs": ["age_group", "WVS Q57 China 2018"],
        "confidence": 0.42,
        "note": "Age estimate conservatively shifted using the public WVS China caution share.",
    },
    "social_influence": {
        "source_type": "rule_estimate",
        "inputs": ["urban_rural", "education_level"],
        "confidence": 0.42,
        "note": "Estimated from urban/rural and education proxies.",
    },
}
TRAIT_FILTER_STANDARDS = {
    "privacy_concern": {
        "label": "Privacy concern",
        "minimum": 0.470,
        "p10": 0.480,
        "p25": 0.515,
        "median": 0.530,
        "p75": 0.565,
        "p90": 0.590,
        "maximum": 0.658,
        "confidence": 0.45,
        "direction": "Higher values mean stronger privacy concern.",
        "source": "2020 Agent pool after WVS China 2018 proxy calibration",
    },
    "innovation_adoption": {
        "label": "Innovation adoption",
        "minimum": 0.432,
        "p10": 0.487,
        "p25": 0.531,
        "median": 0.605,
        "p75": 0.666,
        "p90": 0.718,
        "maximum": 0.839,
        "confidence": 0.47,
        "direction": "Higher values mean stronger willingness to try innovations.",
        "source": "2020 Agent pool after WVS China 2018 proxy calibration",
    },
    "price_sensitivity": {
        "label": "Price sensitivity",
        "minimum": 0.449,
        "p10": 0.533,
        "p25": 0.573,
        "median": 0.623,
        "p75": 0.672,
        "p90": 0.712,
        "maximum": 0.727,
        "confidence": 0.48,
        "direction": "Higher values mean stronger sensitivity to price changes.",
        "source": "2020 synthetic Agent pool weighted percentiles",
    },
}
REGION_ADJUSTMENT_DEFAULT = {
    "innovation_adoption": 0.0,
    "price_sensitivity": 0.0,
    "privacy_concern": 0.0,
    "social_influence": 0.0,
    "trust_need": 0.0,
    "risk_aversion": 0.0,
}
REGION_ADJUSTMENT_RULES = {
    "北京市": {"innovation_adoption": 0.05, "price_sensitivity": -0.04, "privacy_concern": 0.03, "social_influence": 0.04},
    "上海市": {"innovation_adoption": 0.05, "price_sensitivity": -0.04, "privacy_concern": 0.03, "social_influence": 0.04},
    "天津市": {"innovation_adoption": 0.025, "price_sensitivity": -0.015, "privacy_concern": 0.015, "social_influence": 0.015},
    "重庆市": {"innovation_adoption": 0.015, "price_sensitivity": -0.005, "privacy_concern": 0.01, "social_influence": 0.015},
    "广东省": {"innovation_adoption": 0.04, "price_sensitivity": -0.03, "privacy_concern": 0.02, "social_influence": 0.03},
    "浙江省": {"innovation_adoption": 0.04, "price_sensitivity": -0.03, "privacy_concern": 0.02, "social_influence": 0.03},
    "江苏省": {"innovation_adoption": 0.035, "price_sensitivity": -0.025, "privacy_concern": 0.02, "social_influence": 0.025},
    "福建省": {"innovation_adoption": 0.02, "price_sensitivity": -0.01, "privacy_concern": 0.01, "social_influence": 0.015},
    "山东省": {"innovation_adoption": 0.005, "price_sensitivity": 0.0, "privacy_concern": 0.0, "social_influence": 0.005},
    "湖北省": {"innovation_adoption": 0.005, "price_sensitivity": 0.0, "privacy_concern": 0.0, "social_influence": 0.005},
    "湖南省": {"innovation_adoption": 0.0, "price_sensitivity": 0.005, "privacy_concern": 0.0, "social_influence": 0.0},
    "安徽省": {"innovation_adoption": 0.0, "price_sensitivity": 0.005, "privacy_concern": 0.0, "social_influence": 0.0},
    "江西省": {"innovation_adoption": -0.005, "price_sensitivity": 0.01, "privacy_concern": 0.0, "social_influence": -0.005},
    "四川省": {"innovation_adoption": 0.005, "price_sensitivity": 0.005, "privacy_concern": 0.0, "social_influence": 0.005},
    "辽宁省": {"innovation_adoption": 0.0, "price_sensitivity": 0.01, "privacy_concern": 0.0, "social_influence": 0.0},
    "陕西省": {"innovation_adoption": 0.0, "price_sensitivity": 0.01, "privacy_concern": 0.0, "social_influence": 0.0},
    "海南省": {"innovation_adoption": 0.005, "price_sensitivity": 0.005, "privacy_concern": 0.005, "social_influence": 0.005},
    "河南省": {"innovation_adoption": -0.02, "price_sensitivity": 0.035, "privacy_concern": -0.005, "social_influence": -0.01},
    "河北省": {"innovation_adoption": -0.015, "price_sensitivity": 0.03, "privacy_concern": -0.005, "social_influence": -0.005},
    "山西省": {"innovation_adoption": -0.015, "price_sensitivity": 0.03, "privacy_concern": -0.005, "social_influence": -0.005},
    "吉林省": {"innovation_adoption": -0.015, "price_sensitivity": 0.03, "privacy_concern": -0.005, "social_influence": -0.005},
    "黑龙江省": {"innovation_adoption": -0.02, "price_sensitivity": 0.035, "privacy_concern": -0.005, "social_influence": -0.01},
    "内蒙古自治区": {"innovation_adoption": -0.015, "price_sensitivity": 0.03, "privacy_concern": -0.005, "social_influence": -0.005},
    "广西壮族自治区": {"innovation_adoption": -0.015, "price_sensitivity": 0.03, "privacy_concern": -0.005, "social_influence": -0.005},
    "贵州省": {"innovation_adoption": -0.025, "price_sensitivity": 0.04, "privacy_concern": -0.005, "social_influence": -0.01},
    "甘肃省": {"innovation_adoption": -0.025, "price_sensitivity": 0.04, "privacy_concern": -0.005, "social_influence": -0.01},
    "云南省": {"innovation_adoption": -0.02, "price_sensitivity": 0.035, "privacy_concern": -0.005, "social_influence": -0.01},
    "新疆维吾尔自治区": {"innovation_adoption": -0.025, "price_sensitivity": 0.04, "privacy_concern": -0.005, "social_influence": -0.01},
    "宁夏回族自治区": {"innovation_adoption": -0.025, "price_sensitivity": 0.04, "privacy_concern": -0.005, "social_influence": -0.01},
    "青海省": {"innovation_adoption": -0.03, "price_sensitivity": 0.045, "privacy_concern": -0.01, "social_influence": -0.015},
    "西藏自治区": {"innovation_adoption": -0.03, "price_sensitivity": 0.045, "privacy_concern": -0.01, "social_influence": -0.015},
    "香港特别行政区": {"innovation_adoption": 0.05, "price_sensitivity": -0.04, "privacy_concern": 0.04, "social_influence": 0.04},
    "澳门特别行政区": {"innovation_adoption": 0.04, "price_sensitivity": -0.035, "privacy_concern": 0.035, "social_influence": 0.03},
}
CITY_TIER_ADJUSTMENTS = {
    "tier_1": {"innovation_adoption": 0.035, "price_sensitivity": -0.025, "privacy_concern": 0.02, "social_influence": 0.025},
    "new_tier_1": {"innovation_adoption": 0.025, "price_sensitivity": -0.015, "privacy_concern": 0.015, "social_influence": 0.02},
    "provincial_capital": {"innovation_adoption": 0.015, "price_sensitivity": -0.005, "privacy_concern": 0.01, "social_influence": 0.01},
    "standard_city": {"innovation_adoption": 0.0, "price_sensitivity": 0.0, "privacy_concern": 0.0, "social_influence": 0.0},
}
CITY_TIER_RULES = {
    "北京市": "tier_1",
    "上海市": "tier_1",
    "广州市": "tier_1",
    "深圳市": "tier_1",
    "成都市": "new_tier_1",
    "杭州市": "new_tier_1",
    "重庆市": "new_tier_1",
    "武汉市": "new_tier_1",
    "西安市": "new_tier_1",
    "苏州市": "new_tier_1",
    "南京市": "new_tier_1",
    "天津市": "new_tier_1",
    "郑州市": "new_tier_1",
    "长沙市": "new_tier_1",
    "东莞市": "new_tier_1",
    "佛山市": "new_tier_1",
    "宁波市": "new_tier_1",
    "青岛市": "new_tier_1",
    "沈阳市": "new_tier_1",
    "昆明市": "new_tier_1",
    "济南市": "new_tier_1",
    "厦门市": "new_tier_1",
    "福州市": "provincial_capital",
    "合肥市": "provincial_capital",
    "南昌市": "provincial_capital",
    "太原市": "provincial_capital",
    "石家庄市": "provincial_capital",
    "长春市": "provincial_capital",
    "哈尔滨市": "provincial_capital",
    "南宁市": "provincial_capital",
    "贵阳市": "provincial_capital",
    "兰州市": "provincial_capital",
    "海口市": "provincial_capital",
    "银川市": "provincial_capital",
    "西宁市": "provincial_capital",
    "拉萨市": "provincial_capital",
    "乌鲁木齐市": "provincial_capital",
    "呼和浩特市": "provincial_capital",
}


def get_connection(database_file: Path = DATABASE_FILE) -> sqlite3.Connection:
    database_file.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(database_file)
    connection.row_factory = sqlite3.Row
    return connection


def init_database(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS population_cells (
            cell_id TEXT PRIMARY KEY,
            country TEXT NOT NULL,
            region_level TEXT NOT NULL,
            province TEXT,
            province_code TEXT,
            city TEXT,
            city_code TEXT,
            county TEXT,
            county_code TEXT,
            urban_rural TEXT NOT NULL DEFAULT 'total',
            year INTEGER NOT NULL,
            population REAL NOT NULL,
            household_size REAL,
            male_female_ratio REAL,
            age_0_14_pct REAL,
            age_15_59_pct REAL,
            age_60_pct REAL,
            age_65_pct REAL,
            source_file TEXT NOT NULL,
            coord TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS synthetic_agents (
            agent_id TEXT PRIMARY KEY,
            cell_id TEXT NOT NULL,
            country TEXT NOT NULL,
            region_level TEXT NOT NULL,
            province TEXT,
            city TEXT,
            county TEXT,
            year INTEGER NOT NULL,
            age_group TEXT NOT NULL,
            gender TEXT NOT NULL,
            urban_rural TEXT NOT NULL,
            education_level TEXT NOT NULL,
            income_band TEXT NOT NULL,
            weight REAL NOT NULL,
            traits_json TEXT NOT NULL,
            trait_confidence_json TEXT,
            confidence REAL NOT NULL,
            tags_json TEXT NOT NULL,
            sources_json TEXT NOT NULL,
            lineage_json TEXT,
            version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (cell_id) REFERENCES population_cells(cell_id)
        );

        CREATE TABLE IF NOT EXISTS agent_tags (
            tag TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            PRIMARY KEY (tag, agent_id),
            FOREIGN KEY (agent_id) REFERENCES synthetic_agents(agent_id)
        );

        CREATE INDEX IF NOT EXISTS idx_cells_region
            ON population_cells(country, province, city, county, year);
        CREATE INDEX IF NOT EXISTS idx_cells_year
            ON population_cells(year);
        CREATE INDEX IF NOT EXISTS idx_agents_cell
            ON synthetic_agents(cell_id);
        CREATE INDEX IF NOT EXISTS idx_agents_year
            ON synthetic_agents(year);
        CREATE INDEX IF NOT EXISTS idx_agents_profile
            ON synthetic_agents(country, province, city, county, age_group, gender);
        CREATE INDEX IF NOT EXISTS idx_agent_tags_agent
            ON agent_tags(agent_id);

        CREATE TABLE IF NOT EXISTS cohorts (
            cohort_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            filters_json TEXT NOT NULL,
            result_json TEXT NOT NULL,
            matched_agents INTEGER NOT NULL,
            total_weight REAL NOT NULL,
            in_comparison_pool INTEGER NOT NULL DEFAULT 0,
            comparison_added_at TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS simulation_runs (
            simulation_id TEXT PRIMARY KEY,
            cohort_id TEXT NOT NULL,
            scenario TEXT NOT NULL,
            model_version TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
        );

        CREATE TABLE IF NOT EXISTS llm_agent_runs (
            llm_run_id TEXT PRIMARY KEY,
            simulation_id TEXT NOT NULL UNIQUE,
            cohort_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            requested_sample_size INTEGER NOT NULL,
            completed_decisions INTEGER NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
        );

        CREATE TABLE IF NOT EXISTS llm_agent_decisions (
            decision_id TEXT PRIMARY KEY,
            llm_run_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            represented_weight REAL NOT NULL,
            deterministic_probability REAL NOT NULL,
            llm_probability REAL NOT NULL,
            hybrid_probability REAL NOT NULL,
            decision TEXT NOT NULL,
            willingness_to_pay REAL,
            drivers_json TEXT NOT NULL,
            barriers_json TEXT NOT NULL,
            reason TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            raw_response_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (llm_run_id) REFERENCES llm_agent_runs(llm_run_id),
            FOREIGN KEY (agent_id) REFERENCES synthetic_agents(agent_id)
        );

        CREATE TABLE IF NOT EXISTS factor_graph_snapshots (
            graph_id TEXT PRIMARY KEY,
            simulation_id TEXT NOT NULL UNIQUE,
            cohort_id TEXT NOT NULL,
            model_version TEXT NOT NULL,
            graph_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
        );

        CREATE TABLE IF NOT EXISTS factor_graph_nodes (
            graph_id TEXT NOT NULL,
            node_id TEXT NOT NULL,
            node_type TEXT NOT NULL,
            label TEXT NOT NULL,
            value_json TEXT NOT NULL,
            confidence REAL,
            metadata_json TEXT NOT NULL,
            PRIMARY KEY (graph_id, node_id),
            FOREIGN KEY (graph_id) REFERENCES factor_graph_snapshots(graph_id)
        );

        CREATE TABLE IF NOT EXISTS factor_graph_edges (
            graph_id TEXT NOT NULL,
            edge_id TEXT NOT NULL,
            source_node_id TEXT NOT NULL,
            target_node_id TEXT NOT NULL,
            relation TEXT NOT NULL,
            weight REAL NOT NULL,
            contribution REAL NOT NULL,
            polarity TEXT NOT NULL,
            explanation TEXT NOT NULL,
            PRIMARY KEY (graph_id, edge_id),
            FOREIGN KEY (graph_id) REFERENCES factor_graph_snapshots(graph_id)
        );

        CREATE TABLE IF NOT EXISTS reports (
            report_id TEXT PRIMARY KEY,
            simulation_id TEXT NOT NULL,
            cohort_id TEXT NOT NULL,
            title TEXT NOT NULL,
            report_markdown TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
        );

        CREATE TABLE IF NOT EXISTS cohort_comparisons (
            comparison_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            scenario TEXT NOT NULL,
            model_version TEXT NOT NULL,
            cohort_ids_json TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS comparison_reports (
            comparison_report_id TEXT PRIMARY KEY,
            comparison_id TEXT NOT NULL,
            title TEXT NOT NULL,
            report_markdown TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (comparison_id) REFERENCES cohort_comparisons(comparison_id)
        );

        CREATE TABLE IF NOT EXISTS calibration_feedback (
            feedback_id TEXT PRIMARY KEY,
            simulation_id TEXT NOT NULL,
            cohort_id TEXT NOT NULL,
            predicted_adoption_rate REAL NOT NULL,
            actual_adoption_rate REAL NOT NULL,
            prediction_error REAL NOT NULL,
            observed_flags_json TEXT NOT NULL,
            notes TEXT,
            recommendation_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id),
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
        );

        CREATE TABLE IF NOT EXISTS calibration_versions (
            calibration_version_id TEXT PRIMARY KEY,
            cohort_id TEXT NOT NULL,
            source_feedback_ids_json TEXT NOT NULL,
            feedback_count INTEGER NOT NULL,
            average_prediction_error REAL NOT NULL,
            trait_delta_json TEXT NOT NULL,
            scenario_delta_json TEXT NOT NULL,
            behavior_delta_json TEXT NOT NULL,
            confidence_delta_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (cohort_id) REFERENCES cohorts(cohort_id)
        );

        CREATE INDEX IF NOT EXISTS idx_cohorts_created
            ON cohorts(created_at);
        CREATE INDEX IF NOT EXISTS idx_simulations_cohort
            ON simulation_runs(cohort_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_llm_agent_runs_cohort
            ON llm_agent_runs(cohort_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_llm_agent_decisions_run
            ON llm_agent_decisions(llm_run_id, agent_id);
        CREATE INDEX IF NOT EXISTS idx_factor_graphs_cohort
            ON factor_graph_snapshots(cohort_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_factor_nodes_type
            ON factor_graph_nodes(graph_id, node_type);
        CREATE INDEX IF NOT EXISTS idx_factor_edges_target
            ON factor_graph_edges(graph_id, target_node_id);
        CREATE INDEX IF NOT EXISTS idx_reports_created
            ON reports(created_at);
        CREATE INDEX IF NOT EXISTS idx_reports_simulation
            ON reports(simulation_id);
        CREATE INDEX IF NOT EXISTS idx_comparisons_created
            ON cohort_comparisons(created_at);
        CREATE INDEX IF NOT EXISTS idx_comparison_reports_comparison
            ON comparison_reports(comparison_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_feedback_simulation
            ON calibration_feedback(simulation_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_feedback_cohort
            ON calibration_feedback(cohort_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_calibration_versions_cohort
            ON calibration_versions(cohort_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_agents_privacy_concern
            ON synthetic_agents(CAST(json_extract(traits_json, '$.privacy_concern') AS REAL));
        CREATE INDEX IF NOT EXISTS idx_agents_innovation_adoption
            ON synthetic_agents(CAST(json_extract(traits_json, '$.innovation_adoption') AS REAL));
        CREATE INDEX IF NOT EXISTS idx_agents_price_sensitivity
            ON synthetic_agents(CAST(json_extract(traits_json, '$.price_sensitivity') AS REAL));
        CREATE INDEX IF NOT EXISTS idx_agents_year_privacy_concern
            ON synthetic_agents(year, CAST(json_extract(traits_json, '$.privacy_concern') AS REAL));
        CREATE INDEX IF NOT EXISTS idx_agents_year_innovation_adoption
            ON synthetic_agents(year, CAST(json_extract(traits_json, '$.innovation_adoption') AS REAL));
        CREATE INDEX IF NOT EXISTS idx_agents_year_price_sensitivity
            ON synthetic_agents(year, CAST(json_extract(traits_json, '$.price_sensitivity') AS REAL));

        CREATE TABLE IF NOT EXISTS trait_sources (
            trait_name TEXT PRIMARY KEY,
            source_type TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            note TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trait_source_catalog (
            source_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            publisher TEXT NOT NULL,
            url TEXT NOT NULL,
            source_year INTEGER,
            geography TEXT NOT NULL,
            sample_size INTEGER,
            methodology TEXT NOT NULL,
            license TEXT NOT NULL,
            access_type TEXT NOT NULL,
            commercial_use TEXT NOT NULL,
            redistributable INTEGER NOT NULL,
            representativeness TEXT NOT NULL,
            status TEXT NOT NULL,
            citation TEXT NOT NULL,
            note TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trait_measurements (
            measurement_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            trait_name TEXT NOT NULL,
            measurement_type TEXT NOT NULL,
            raw_value REAL NOT NULL,
            raw_scale_min REAL NOT NULL,
            raw_scale_max REAL NOT NULL,
            normalized_value REAL NOT NULL,
            sample_size INTEGER NOT NULL,
            geography TEXT NOT NULL,
            segment_json TEXT NOT NULL,
            variables_json TEXT NOT NULL,
            normalization_method TEXT NOT NULL,
            mapping_weight REAL NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES trait_source_catalog(source_id)
        );

        CREATE TABLE IF NOT EXISTS trait_calibration_models (
            trait_calibration_version_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            reference_year INTEGER NOT NULL,
            reference_means_json TEXT NOT NULL,
            source_measurement_ids_json TEXT NOT NULL,
            trait_delta_json TEXT NOT NULL,
            trait_confidence_json TEXT NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_trait_measurements_trait
            ON trait_measurements(trait_name, status);
        CREATE INDEX IF NOT EXISTS idx_trait_calibration_status
            ON trait_calibration_models(status, created_at);

        CREATE TABLE IF NOT EXISTS population_base_versions (
            population_base_version_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            reference_year INTEGER NOT NULL,
            scope_rules_json TEXT NOT NULL,
            balancing_method TEXT NOT NULL,
            minimum_agents_per_cell INTEGER NOT NULL,
            note TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_population_base_status
            ON population_base_versions(status, created_at);

        CREATE TABLE IF NOT EXISTS region_adjustments (
            region_name TEXT PRIMARY KEY,
            adjustment_json TEXT NOT NULL,
            source_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            note TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS city_tier_adjustments (
            city_name TEXT PRIMARY KEY,
            city_tier TEXT NOT NULL,
            adjustment_json TEXT NOT NULL,
            source_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            note TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    ensure_column(connection, "synthetic_agents", "trait_confidence_json", "TEXT")
    ensure_column(connection, "synthetic_agents", "lineage_json", "TEXT")
    ensure_column(connection, "synthetic_agents", "trait_calibration_version_id", "TEXT")
    ensure_column(connection, "synthetic_agents", "trait_joint_model_version_id", "TEXT")
    ensure_column(connection, "synthetic_agents", "population_base_version_id", "TEXT")
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agents_trait_calibration_version
        ON synthetic_agents(trait_calibration_version_id)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agents_joint_trait_version
        ON synthetic_agents(year, trait_joint_model_version_id)
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agents_population_base_version
        ON synthetic_agents(population_base_version_id)
        """
    )
    ensure_column(
        connection, "cohorts", "in_comparison_pool", "INTEGER NOT NULL DEFAULT 0"
    )
    ensure_column(connection, "cohorts", "comparison_added_at", "TEXT")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_cohorts_comparison_pool ON cohorts(in_comparison_pool, comparison_added_at)"
    )
    seed_trait_sources(connection)
    seed_trait_source_catalog(connection)
    seed_trait_measurements(connection)
    seed_trait_calibration_model(connection)
    seed_population_base_version(connection)
    seed_region_adjustments(connection)
    seed_city_tier_adjustments(connection)
    init_evaluation_schema(connection)
    init_observed_validation_schema(connection)
    init_scenario_schema(connection)
    init_market_data_schema(connection)
    init_joint_trait_schema(connection)
    seed_joint_trait_model(connection)
    init_behavior_journey_schema(connection)
    init_baseline_schema(connection)
    init_continuous_simulation_schema(connection)
    init_virtual_human_schema(connection)
    init_evidence_schema(connection)
    init_model_benchmark_schema(connection)
    init_study_schema(connection)
    init_conversation_quality_schema(connection)
    connection.commit()


def ensure_column(
    connection: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_type: str,
) -> None:
    columns = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    if column_name not in columns:
        connection.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")


def seed_trait_sources(connection: sqlite3.Connection) -> None:
    updated_at = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            trait_name,
            definition["source_type"],
            json.dumps(definition["inputs"], ensure_ascii=False),
            definition["confidence"],
            definition["note"],
            updated_at,
        )
        for trait_name, definition in TRAIT_SOURCE_DEFINITIONS.items()
    ]
    connection.executemany(
        """
        INSERT INTO trait_sources (
            trait_name, source_type, inputs_json, confidence, note, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(trait_name) DO UPDATE SET
            source_type = excluded.source_type,
            inputs_json = excluded.inputs_json,
            confidence = excluded.confidence,
            note = excluded.note,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def seed_trait_source_catalog(connection: sqlite3.Connection) -> None:
    updated_at = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            item["source_id"],
            item["name"],
            item["publisher"],
            item["url"],
            item["source_year"],
            item["geography"],
            item["sample_size"],
            item["methodology"],
            item["license"],
            item["access_type"],
            item["commercial_use"],
            int(item["redistributable"]),
            item["representativeness"],
            item["status"],
            item["citation"],
            item["note"],
            updated_at,
        )
        for item in TRAIT_SOURCE_CATALOG
    ]
    connection.executemany(
        """
        INSERT INTO trait_source_catalog (
            source_id, name, publisher, url, source_year, geography, sample_size,
            methodology, license, access_type, commercial_use, redistributable,
            representativeness, status, citation, note, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_id) DO UPDATE SET
            name = excluded.name,
            publisher = excluded.publisher,
            url = excluded.url,
            source_year = excluded.source_year,
            geography = excluded.geography,
            sample_size = excluded.sample_size,
            methodology = excluded.methodology,
            license = excluded.license,
            access_type = excluded.access_type,
            commercial_use = excluded.commercial_use,
            redistributable = excluded.redistributable,
            representativeness = excluded.representativeness,
            status = excluded.status,
            citation = excluded.citation,
            note = excluded.note,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def seed_trait_measurements(connection: sqlite3.Connection) -> None:
    created_at = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            item["measurement_id"],
            item["source_id"],
            item["trait_name"],
            item["measurement_type"],
            item["raw_value"],
            item["raw_scale_min"],
            item["raw_scale_max"],
            item["normalized_value"],
            item["sample_size"],
            item["geography"],
            json.dumps(item["segment"], ensure_ascii=False),
            json.dumps(item["variables"], ensure_ascii=False),
            item["normalization_method"],
            item["mapping_weight"],
            item["confidence"],
            item["status"],
            item["note"],
            created_at,
        )
        for item in TRAIT_SOURCE_MEASUREMENTS
    ]
    connection.executemany(
        """
        INSERT INTO trait_measurements (
            measurement_id, source_id, trait_name, measurement_type, raw_value,
            raw_scale_min, raw_scale_max, normalized_value, sample_size, geography,
            segment_json, variables_json, normalization_method, mapping_weight,
            confidence, status, note, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(measurement_id) DO UPDATE SET
            source_id = excluded.source_id,
            trait_name = excluded.trait_name,
            measurement_type = excluded.measurement_type,
            raw_value = excluded.raw_value,
            raw_scale_min = excluded.raw_scale_min,
            raw_scale_max = excluded.raw_scale_max,
            normalized_value = excluded.normalized_value,
            sample_size = excluded.sample_size,
            geography = excluded.geography,
            segment_json = excluded.segment_json,
            variables_json = excluded.variables_json,
            normalization_method = excluded.normalization_method,
            mapping_weight = excluded.mapping_weight,
            confidence = excluded.confidence,
            status = excluded.status,
            note = excluded.note
        """,
        rows,
    )


def seed_trait_calibration_model(connection: sqlite3.Connection) -> None:
    measurements = [
        item for item in TRAIT_SOURCE_MEASUREMENTS if item["status"] == "active"
    ]
    trait_delta = {
        item["trait_name"]: round(
            item["mapping_weight"]
            * (
                item["normalized_value"]
                - TRAIT_CALIBRATION_REFERENCE_MEANS[item["trait_name"]]
            ),
            4,
        )
        for item in measurements
    }
    trait_confidence = {
        item["trait_name"]: item["confidence"] for item in measurements
    }
    created_at = datetime.now(timezone.utc).isoformat()
    connection.execute(
        "UPDATE trait_calibration_models SET status = 'superseded' WHERE status = 'active' AND trait_calibration_version_id != ?",
        (ACTIVE_TRAIT_CALIBRATION_VERSION,),
    )
    connection.execute(
        """
        INSERT INTO trait_calibration_models (
            trait_calibration_version_id, status, reference_year,
            reference_means_json, source_measurement_ids_json, trait_delta_json,
            trait_confidence_json, note, created_at
        )
        VALUES (?, 'active', ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(trait_calibration_version_id) DO UPDATE SET
            status = 'active',
            reference_year = excluded.reference_year,
            reference_means_json = excluded.reference_means_json,
            source_measurement_ids_json = excluded.source_measurement_ids_json,
            trait_delta_json = excluded.trait_delta_json,
            trait_confidence_json = excluded.trait_confidence_json,
            note = excluded.note
        """,
        (
            ACTIVE_TRAIT_CALIBRATION_VERSION,
            TRAIT_CALIBRATION_REFERENCE_YEAR,
            json.dumps(TRAIT_CALIBRATION_REFERENCE_MEANS, ensure_ascii=False),
            json.dumps(
                [item["measurement_id"] for item in measurements],
                ensure_ascii=False,
            ),
            json.dumps(trait_delta, ensure_ascii=False),
            json.dumps(trait_confidence, ensure_ascii=False),
            "Conservative national proxy calibration. Demographic variation is preserved; only source-backed mean deltas are applied.",
            created_at,
        ),
    )


def seed_population_base_version(connection: sqlite3.Connection) -> None:
    scope_rules = {
        "nation_or_province": "county_total",
        "nation_or_province_with_urban_rural": "city_urban_or_rural",
        "city": "city_urban_plus_rural_or_total_fallback",
        "county": "county_total",
        "municipality": "same rules with province and city aliases normalized",
    }
    created_at = datetime.now(timezone.utc).isoformat()
    connection.execute(
        "UPDATE population_base_versions SET status = 'superseded' WHERE status = 'active' AND population_base_version_id != ?",
        (ACTIVE_POPULATION_BASE_VERSION,),
    )
    connection.execute(
        """
        INSERT INTO population_base_versions (
            population_base_version_id, status, reference_year,
            scope_rules_json, balancing_method, minimum_agents_per_cell,
            note, created_at
        )
        VALUES (?, 'active', ?, ?, ?, ?, ?, ?)
        ON CONFLICT(population_base_version_id) DO UPDATE SET
            status = 'active',
            reference_year = excluded.reference_year,
            scope_rules_json = excluded.scope_rules_json,
            balancing_method = excluded.balancing_method,
            minimum_agents_per_cell = excluded.minimum_agents_per_cell,
            note = excluded.note
        """,
        (
            ACTIVE_POPULATION_BASE_VERSION,
            POPULATION_BASE_REFERENCE_YEAR,
            json.dumps(scope_rules, ensure_ascii=False),
            "retain_threshold_plus_minimum_cell_sample_then_normalize_to_cell_population",
            MIN_AGENTS_PER_POPULATION_CELL,
            "One canonical geographic layer is selected per Cohort. Retained Agent weights sum to each source population cell.",
            created_at,
        ),
    )


def seed_region_adjustments(connection: sqlite3.Connection) -> None:
    updated_at = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            region_name,
            json.dumps(adjustment, ensure_ascii=False),
            "rule_estimate",
            0.35,
            "MVP regional adjustment based on broad province-level development and market-readiness assumptions.",
            updated_at,
        )
        for region_name, adjustment in REGION_ADJUSTMENT_RULES.items()
    ]
    connection.executemany(
        """
        INSERT INTO region_adjustments (
            region_name, adjustment_json, source_type, confidence, note, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(region_name) DO UPDATE SET
            adjustment_json = excluded.adjustment_json,
            source_type = excluded.source_type,
            confidence = excluded.confidence,
            note = excluded.note,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def seed_city_tier_adjustments(connection: sqlite3.Connection) -> None:
    updated_at = datetime.now(timezone.utc).isoformat()
    rows = []
    for city_name, city_tier in CITY_TIER_RULES.items():
        rows.append(
            (
                city_name,
                city_tier,
                json.dumps(CITY_TIER_ADJUSTMENTS[city_tier], ensure_ascii=False),
                "rule_estimate",
                0.34,
                "MVP city-tier adjustment based on broad city market-readiness assumptions.",
                updated_at,
            )
        )
    connection.executemany(
        """
        INSERT INTO city_tier_adjustments (
            city_name, city_tier, adjustment_json, source_type, confidence, note, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(city_name) DO UPDATE SET
            city_tier = excluded.city_tier,
            adjustment_json = excluded.adjustment_json,
            source_type = excluded.source_type,
            confidence = excluded.confidence,
            note = excluded.note,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def stable_id(prefix: str, *parts: Any) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_population(value: Any) -> float:
    parsed = parse_float(value)
    if parsed is None:
        return 0.0
    return parsed


def build_cell_id(
    region_level: str,
    province_code: str | None,
    city_code: str | None,
    county_code: str | None,
    urban_rural: str,
    year: int,
) -> str:
    return stable_id(
        "cell",
        DEFAULT_COUNTRY,
        region_level,
        province_code,
        city_code,
        county_code,
        urban_rural,
        year,
    )


def upsert_population_cell(connection: sqlite3.Connection, cell: dict[str, Any]) -> None:
    fields = [
        "cell_id",
        "country",
        "region_level",
        "province",
        "province_code",
        "city",
        "city_code",
        "county",
        "county_code",
        "urban_rural",
        "year",
        "population",
        "household_size",
        "male_female_ratio",
        "age_0_14_pct",
        "age_15_59_pct",
        "age_60_pct",
        "age_65_pct",
        "source_file",
        "coord",
        "created_at",
    ]
    placeholders = ", ".join("?" for _ in fields)
    update_fields = ", ".join(f"{field}=excluded.{field}" for field in fields[1:])
    connection.execute(
        f"""
        INSERT INTO population_cells ({", ".join(fields)})
        VALUES ({placeholders})
        ON CONFLICT(cell_id) DO UPDATE SET {update_fields}
        """,
        [cell.get(field) for field in fields],
    )


def import_census_csv(connection: sqlite3.Connection, csv_file: Path) -> int:
    source_file = csv_file.name
    inserted = 0
    created_at = datetime.now(timezone.utc).isoformat()

    with csv_file.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            is_county = "county" in row
            region_level = "county" if is_county else "city"
            county = row.get("county") if is_county else None
            county_code = row.get("county_code") if is_county else None

            for year in (2010, 2020):
                population_specs = [("total", f"popu_{year}")]
                if not is_county:
                    population_specs.extend(
                        [
                            ("urban", f"popu_urban_{year}"),
                            ("rural", f"popu_rural_{year}"),
                        ]
                    )

                for urban_rural, population_key in population_specs:
                    population = parse_population(row.get(population_key))
                    if population <= 0:
                        continue

                    cell = {
                        "cell_id": build_cell_id(
                            region_level,
                            row.get("province_code"),
                            row.get("city_code"),
                            county_code,
                            urban_rural,
                            year,
                        ),
                        "country": DEFAULT_COUNTRY,
                        "region_level": region_level,
                        "province": row.get("province"),
                        "province_code": row.get("province_code"),
                        "city": row.get("city"),
                        "city_code": row.get("city_code"),
                        "county": county,
                        "county_code": county_code,
                        "urban_rural": urban_rural,
                        "year": year,
                        "population": population,
                        "household_size": parse_float(row.get(f"household_{year}")),
                        "male_female_ratio": parse_float(row.get(f"male_female_{year}")),
                        "age_0_14_pct": parse_float(row.get(f"age_0_14_{year}")),
                        "age_15_59_pct": parse_float(row.get(f"age_15_59_{year}")),
                        "age_60_pct": parse_float(row.get(f"age_60_{year}")),
                        "age_65_pct": parse_float(row.get(f"age_65_{year}")),
                        "source_file": source_file,
                        "coord": row.get("coord"),
                        "created_at": created_at,
                    }
                    upsert_population_cell(connection, cell)
                    inserted += 1

    connection.commit()
    return inserted


def age_group_share(cell: sqlite3.Row, age_group: str) -> float:
    if age_group == "0-14":
        return max((cell["age_0_14_pct"] or 0.0) / 100.0, 0.0)
    if age_group in WORKING_AGE_SPLITS:
        working_age_share = max((cell["age_15_59_pct"] or 0.0) / 100.0, 0.0)
        return working_age_share * WORKING_AGE_SPLITS[age_group]
    if age_group == "60-64":
        age_60_share = max((cell["age_60_pct"] or 0.0) / 100.0, 0.0)
        age_65_share = max((cell["age_65_pct"] or 0.0) / 100.0, 0.0)
        return max(age_60_share - age_65_share, 0.0)
    if age_group == "65+":
        return max((cell["age_65_pct"] or 0.0) / 100.0, 0.0)
    return 0.0


def broad_age_group(age_group: str) -> str:
    if age_group == "0-14":
        return "child"
    if age_group in {"15-17", "18-24"}:
        return "young"
    if age_group in {"25-34", "35-44"}:
        return "adult"
    if age_group == "45-59":
        return "late_working_age"
    return "senior"


def gender_share(cell: sqlite3.Row, gender: str) -> float:
    ratio = cell["male_female_ratio"]
    if ratio is None or ratio <= 0:
        return 0.5
    male_share = ratio / (ratio + 100.0)
    return male_share if gender == "male" else 1.0 - male_share


def education_share(age_group: str, education_level: str, urban_rural: str) -> float:
    group = broad_age_group(age_group)
    if group == "child":
        shares = {"low": 0.82, "middle": 0.17, "high": 0.01}
    elif group == "young":
        shares = {"low": 0.20, "middle": 0.55, "high": 0.25}
    elif group == "adult":
        shares = {"low": 0.28, "middle": 0.52, "high": 0.20}
    elif group == "late_working_age":
        shares = {"low": 0.38, "middle": 0.48, "high": 0.14}
    else:
        shares = {"low": 0.58, "middle": 0.34, "high": 0.08}

    urban_lift = {"low": -0.05, "middle": 0.0, "high": 0.05}
    rural_lift = {"low": 0.07, "middle": 0.0, "high": -0.07}
    lift = urban_lift if urban_rural == "urban" else rural_lift if urban_rural == "rural" else {}
    return max(shares[education_level] + lift.get(education_level, 0.0), 0.01)


def income_share(education_level: str, income_band: str, urban_rural: str) -> float:
    if education_level == "high":
        shares = {"low": 0.16, "middle": 0.47, "high": 0.37}
    elif education_level == "middle":
        shares = {"low": 0.28, "middle": 0.52, "high": 0.20}
    else:
        shares = {"low": 0.48, "middle": 0.40, "high": 0.12}

    if urban_rural == "rural":
        adjustment = {"low": 0.08, "middle": 0.0, "high": -0.08}
        return max(shares[income_band] + adjustment[income_band], 0.01)
    return shares[income_band]


def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return min(max(value, minimum), maximum)


def build_traits(
    age_group: str,
    gender: str,
    urban_rural: str,
    education_level: str,
    income_band: str,
) -> dict[str, float]:
    age_factor = {
        "0-14": 0.25,
        "15-17": 0.48,
        "18-24": 0.68,
        "25-34": 0.64,
        "35-44": 0.56,
        "45-59": 0.46,
        "60-64": 0.40,
        "65+": 0.34,
    }[age_group]
    education_factor = {"low": 0.25, "middle": 0.50, "high": 0.74}[education_level]
    income_factor = {"low": 0.28, "middle": 0.52, "high": 0.76}[income_band]
    urban_factor = {"rural": 0.35, "total": 0.50, "urban": 0.65}[urban_rural]
    gender_factor = 0.03 if gender == "female" else -0.01

    return {
        "risk_aversion": round(
            clamp(
                0.45
                + (0.14 if broad_age_group(age_group) == "senior" else 0.0)
                + (0.05 if age_group == "45-59" else 0.0)
                - income_factor * 0.12
            ),
            3,
        ),
        "price_sensitivity": round(clamp(0.78 - income_factor * 0.35), 3),
        "privacy_concern": round(
            clamp(0.48 + education_factor * 0.18 + gender_factor),
            3,
        ),
        "innovation_adoption": round(
            clamp(0.22 + age_factor * 0.28 + education_factor * 0.27 + urban_factor * 0.13),
            3,
        ),
        "trust_need": round(
            clamp(0.52 + (0.12 if broad_age_group(age_group) == "senior" else 0.0)),
            3,
        ),
        "social_influence": round(
            clamp(0.34 + urban_factor * 0.15 + education_factor * 0.12),
            3,
        ),
    }


def get_region_adjustment(connection: sqlite3.Connection, province: str | None) -> dict[str, Any]:
    if not province:
        return {
            "region_name": None,
            "adjustment": REGION_ADJUSTMENT_DEFAULT,
            "source_type": "none",
            "confidence": 0.0,
            "note": "No province-level adjustment applied.",
        }
    row = connection.execute(
        "SELECT * FROM region_adjustments WHERE region_name = ?",
        (province,),
    ).fetchone()
    if row is None:
        return {
            "region_name": province,
            "adjustment": REGION_ADJUSTMENT_DEFAULT,
            "source_type": "default",
            "confidence": 0.25,
            "note": "No custom regional adjustment; using neutral defaults.",
        }
    return {
        "region_name": row["region_name"],
        "adjustment": json.loads(row["adjustment_json"]),
        "source_type": row["source_type"],
        "confidence": row["confidence"],
        "note": row["note"],
    }


def get_city_tier_adjustment(connection: sqlite3.Connection, city: str | None) -> dict[str, Any]:
    if not city:
        return {
            "city_name": None,
            "city_tier": "unknown",
            "adjustment": REGION_ADJUSTMENT_DEFAULT,
            "source_type": "none",
            "confidence": 0.0,
            "note": "No city-tier adjustment applied.",
        }
    row = connection.execute(
        "SELECT * FROM city_tier_adjustments WHERE city_name = ?",
        (city,),
    ).fetchone()
    if row is None:
        return {
            "city_name": city,
            "city_tier": "standard_city",
            "adjustment": CITY_TIER_ADJUSTMENTS["standard_city"],
            "source_type": "default",
            "confidence": 0.25,
            "note": "No custom city-tier adjustment; using standard city defaults.",
        }
    return {
        "city_name": row["city_name"],
        "city_tier": row["city_tier"],
        "adjustment": json.loads(row["adjustment_json"]),
        "source_type": row["source_type"],
        "confidence": row["confidence"],
        "note": row["note"],
    }


def combine_adjustments(*adjustments: dict[str, Any]) -> dict[str, float]:
    combined = dict(REGION_ADJUSTMENT_DEFAULT)
    for item in adjustments:
        adjustment = item.get("adjustment") or {}
        for trait_name, value in adjustment.items():
            combined[trait_name] = combined.get(trait_name, 0.0) + value
    return {
        trait_name: round(value, 3)
        for trait_name, value in combined.items()
    }


def apply_trait_adjustment(
    traits: dict[str, float],
    adjustment: dict[str, float],
) -> dict[str, float]:
    adjusted = {}
    for trait_name, value in traits.items():
        adjusted[trait_name] = round(clamp(value + adjustment.get(trait_name, 0.0)), 3)
    return adjusted


def get_active_trait_calibration(connection: sqlite3.Connection) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT * FROM trait_calibration_models
        WHERE status = 'active'
        ORDER BY created_at DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return {
            "trait_calibration_version_id": None,
            "reference_year": None,
            "reference_means": {},
            "source_measurement_ids": [],
            "trait_delta": {},
            "trait_confidence": {},
            "note": "No source-backed trait calibration is active.",
        }
    return {
        "trait_calibration_version_id": row["trait_calibration_version_id"],
        "reference_year": row["reference_year"],
        "reference_means": json.loads(row["reference_means_json"]),
        "source_measurement_ids": json.loads(row["source_measurement_ids_json"]),
        "trait_delta": json.loads(row["trait_delta_json"]),
        "trait_confidence": json.loads(row["trait_confidence_json"]),
        "note": row["note"],
        "created_at": row["created_at"],
    }


def apply_source_trait_calibration(
    traits: dict[str, float],
    calibration: dict[str, Any],
) -> dict[str, float]:
    return apply_trait_adjustment(traits, calibration.get("trait_delta", {}))


def build_trait_confidence(
    calibration: dict[str, Any] | None = None,
) -> dict[str, float]:
    confidence = {
        trait_name: definition["confidence"]
        for trait_name, definition in TRAIT_SOURCE_DEFINITIONS.items()
    }
    if not calibration:
        return confidence
    measurement_confidence = calibration.get("trait_confidence", {})
    for trait_name, source_confidence in measurement_confidence.items():
        base = confidence.get(trait_name, 0.0)
        confidence[trait_name] = round(
            clamp(base + 0.20 * (float(source_confidence) - base)), 3
        )
    return confidence


def build_agent_lineage(
    cell: sqlite3.Row,
    age_group: str,
    region_adjustment: dict[str, Any],
    city_tier_adjustment: dict[str, Any],
    combined_adjustment: dict[str, float],
    trait_calibration: dict[str, Any],
) -> dict[str, Any]:
    if age_group in WORKING_AGE_SPLITS:
        age_source = "age_15_59_pct split by rule"
    elif age_group == "60-64":
        age_source = "age_60_pct - age_65_pct"
    elif age_group == "65+":
        age_source = "age_65_pct"
    else:
        age_source = "age_0_14_pct"
    return {
        "population_source": cell["source_file"],
        "population_fields": [
            "population",
            "male_female_ratio",
            "age_0_14_pct",
            "age_15_59_pct",
            "age_60_pct",
            "age_65_pct",
        ],
        "age_group_source": age_source,
        "education_source": "rule_estimate_from_age_and_urban_rural",
        "income_source": "rule_estimate_from_education_and_urban_rural",
        "trait_source": "v2_rule_plus_source_proxy_calibration",
        "region_adjustment": {
            "region_name": region_adjustment.get("region_name"),
            "adjustment": region_adjustment.get("adjustment"),
            "source_type": region_adjustment.get("source_type"),
            "confidence": region_adjustment.get("confidence"),
            "note": region_adjustment.get("note"),
        },
        "city_tier_adjustment": {
            "city_name": city_tier_adjustment.get("city_name"),
            "city_tier": city_tier_adjustment.get("city_tier"),
            "adjustment": city_tier_adjustment.get("adjustment"),
            "source_type": city_tier_adjustment.get("source_type"),
            "confidence": city_tier_adjustment.get("confidence"),
            "note": city_tier_adjustment.get("note"),
        },
        "combined_trait_adjustment": combined_adjustment,
        "source_trait_calibration": {
            "trait_calibration_version_id": trait_calibration.get(
                "trait_calibration_version_id"
            ),
            "reference_year": trait_calibration.get("reference_year"),
            "source_measurement_ids": trait_calibration.get(
                "source_measurement_ids", []
            ),
            "trait_delta": trait_calibration.get("trait_delta", {}),
            "trait_confidence": trait_calibration.get("trait_confidence", {}),
            "note": trait_calibration.get("note"),
        },
        "lineage_note": "Population and geography are census-derived. Latent traits preserve demographic rules and add a bounded, source-backed national proxy calibration where qualified measurements exist.",
    }


def build_joint_trait_lineage(
    pre_joint_traits: dict[str, float],
    joint_traits: dict[str, float],
    model: dict[str, Any],
) -> dict[str, Any]:
    return {
        "trait_joint_model_version_id": model.get(
            "trait_joint_model_version_id"
        ),
        "method": model.get("method"),
        "evidence_level": model.get("evidence_level"),
        "confidence": model.get("confidence"),
        "deterministic_seed": model.get("deterministic_seed"),
        "group_fields": model.get("group_fields", []),
        "baseline_retention": model.get("baseline_retention"),
        "pre_joint_traits": {
            name: round(float(pre_joint_traits[name]), 6)
            for name in JOINT_TRAIT_NAMES
        },
        "joint_delta": {
            name: round(
                float(joint_traits[name]) - float(pre_joint_traits[name]), 6
            )
            for name in JOINT_TRAIT_NAMES
        },
        "note": model.get("note"),
    }


def aggregate_agent_confidence(trait_confidence: dict[str, float]) -> float:
    if not trait_confidence:
        return 0.0
    return round(sum(trait_confidence.values()) / len(trait_confidence), 3)


def build_tags(cell: sqlite3.Row, agent: dict[str, Any], traits: dict[str, float]) -> list[str]:
    tags = {
        "china_user",
        f"year_{agent['year']}",
        f"region_{agent['region_level']}",
        f"age_{agent['age_group'].replace('+', 'plus').replace('-', '_')}",
        f"gender_{agent['gender']}",
        f"urban_rural_{agent['urban_rural']}",
        f"education_{agent['education_level']}",
        f"income_{agent['income_band']}",
    }
    if cell["province"]:
        tags.add(f"province_{cell['province']}")
    if cell["city"]:
        tags.add(f"city_{cell['city']}")
    if cell["county"]:
        tags.add(f"county_{cell['county']}")
    for trait_name, trait_value in traits.items():
        if trait_value >= 0.65:
            tags.add(f"high_{trait_name}")
        elif trait_value <= 0.35:
            tags.add(f"low_{trait_name}")
    return sorted(tags)


def insert_agent(connection: sqlite3.Connection, agent: dict[str, Any], tags: list[str]) -> None:
    fields = [
        "agent_id",
        "cell_id",
        "country",
        "region_level",
        "province",
        "city",
        "county",
        "year",
        "age_group",
        "gender",
        "urban_rural",
        "education_level",
        "income_band",
        "weight",
        "traits_json",
        "trait_confidence_json",
        "confidence",
        "tags_json",
        "sources_json",
        "lineage_json",
        "version",
        "created_at",
    ]
    placeholders = ", ".join("?" for _ in fields)
    update_fields = ", ".join(f"{field}=excluded.{field}" for field in fields[1:])
    connection.execute(
        f"""
        INSERT INTO synthetic_agents ({", ".join(fields)})
        VALUES ({placeholders})
        ON CONFLICT(agent_id) DO UPDATE SET {update_fields}
        """,
        [agent[field] for field in fields],
    )
    connection.executemany(
        "INSERT OR IGNORE INTO agent_tags (tag, agent_id) VALUES (?, ?)",
        [(tag, agent["agent_id"]) for tag in tags],
    )


def get_active_population_base(connection: sqlite3.Connection) -> dict[str, Any]:
    row = connection.execute(
        """
        SELECT * FROM population_base_versions
        WHERE status = 'active'
        ORDER BY created_at DESC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return {
            "population_base_version_id": None,
            "reference_year": None,
            "scope_rules": {},
            "balancing_method": None,
            "minimum_agents_per_cell": 0,
            "note": "No active population base version.",
        }
    return {
        "population_base_version_id": row["population_base_version_id"],
        "reference_year": row["reference_year"],
        "scope_rules": json.loads(row["scope_rules_json"]),
        "balancing_method": row["balancing_method"],
        "minimum_agents_per_cell": row["minimum_agents_per_cell"],
        "note": row["note"],
        "created_at": row["created_at"],
    }


def canonical_population_cells(
    connection: sqlite3.Connection,
    year: int,
) -> list[sqlite3.Row]:
    rows = connection.execute(
        """
        SELECT * FROM population_cells
        WHERE year = ? AND population > 0
        ORDER BY region_level, province, city, county, urban_rural
        """,
        (year,),
    ).fetchall()
    city_components: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        if row["region_level"] != "city":
            continue
        key = (str(row["province"] or ""), str(row["city"] or ""))
        if row["urban_rural"] in {"urban", "rural"}:
            city_components.setdefault(key, set()).add(str(row["urban_rural"]))

    selected = []
    for row in rows:
        if row["region_level"] == "county" and row["urban_rural"] == "total":
            selected.append(row)
            continue
        if row["region_level"] != "city":
            continue
        key = (str(row["province"] or ""), str(row["city"] or ""))
        has_complete_split = city_components.get(key, set()) == {"urban", "rural"}
        if has_complete_split and row["urban_rural"] in {"urban", "rural"}:
            selected.append(row)
        elif not has_complete_split and row["urban_rural"] == "total":
            selected.append(row)
    return selected


def has_valid_age_profile(values: dict[str, Any] | sqlite3.Row) -> bool:
    keys = ("age_0_14_pct", "age_15_59_pct", "age_60_pct", "age_65_pct")
    parsed = [values[key] for key in keys]
    if any(value is None for value in parsed):
        return False
    broad_total = float(parsed[0]) + float(parsed[1]) + float(parsed[2])
    return 95.0 <= broad_total <= 105.0 and 0.0 <= float(parsed[3]) <= float(parsed[2])


def weighted_demographic_profile(rows: list[sqlite3.Row]) -> dict[str, float]:
    valid = [row for row in rows if has_valid_age_profile(row)]
    total = sum(float(row["population"] or 0.0) for row in valid)
    if total <= 0:
        return {
            "male_female_ratio": 105.07,
            "age_0_14_pct": 17.95,
            "age_15_59_pct": 63.35,
            "age_60_pct": 18.70,
            "age_65_pct": 13.50,
        }
    profile = {}
    for field in (
        "male_female_ratio",
        "age_0_14_pct",
        "age_15_59_pct",
        "age_60_pct",
        "age_65_pct",
    ):
        available = [row for row in valid if row[field] is not None]
        field_weight = sum(float(row["population"] or 0.0) for row in available)
        if field_weight <= 0:
            continue
        profile[field] = sum(
            float(row[field]) * float(row["population"] or 0.0) for row in available
        ) / field_weight
    profile.setdefault("male_female_ratio", 105.07)
    return profile


def build_demographic_profile_context(
    connection: sqlite3.Connection,
    year: int,
) -> dict[str, Any]:
    city_total_rows = connection.execute(
        """
        SELECT * FROM population_cells
        WHERE year = ? AND region_level = 'city' AND urban_rural = 'total'
          AND population > 0
        """,
        (year,),
    ).fetchall()
    by_city = {
        (str(row["province"] or ""), str(row["city"] or "")): row
        for row in city_total_rows
    }
    province_rows: dict[str, list[sqlite3.Row]] = {}
    for row in city_total_rows:
        province_rows.setdefault(str(row["province"] or ""), []).append(row)
    return {
        "by_city": by_city,
        "by_province": {
            province: weighted_demographic_profile(rows)
            for province, rows in province_rows.items()
        },
        "national": weighted_demographic_profile(city_total_rows),
    }


def resolve_cell_demographic_profile(
    cell: sqlite3.Row,
    context: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    resolved = row_to_dict(cell)
    parent_city = context["by_city"].get(
        (str(cell["province"] or ""), str(cell["city"] or ""))
    )
    province_profile = context["by_province"].get(str(cell["province"] or ""))
    national_profile = context["national"]
    if has_valid_age_profile(cell):
        age_source = "population_cell"
    elif parent_city is not None and has_valid_age_profile(parent_city):
        age_source = "parent_city_total"
        for field in ("age_0_14_pct", "age_15_59_pct", "age_60_pct", "age_65_pct"):
            resolved[field] = parent_city[field]
    elif province_profile and has_valid_age_profile(province_profile):
        age_source = "province_city_weighted_profile"
        for field in ("age_0_14_pct", "age_15_59_pct", "age_60_pct", "age_65_pct"):
            resolved[field] = province_profile[field]
    else:
        age_source = "national_city_weighted_profile"
        for field in ("age_0_14_pct", "age_15_59_pct", "age_60_pct", "age_65_pct"):
            resolved[field] = national_profile[field]

    if cell["male_female_ratio"] is not None and cell["male_female_ratio"] > 0:
        gender_source = "population_cell"
    elif parent_city is not None and parent_city["male_female_ratio"]:
        gender_source = "parent_city_total"
        resolved["male_female_ratio"] = parent_city["male_female_ratio"]
    elif province_profile and province_profile.get("male_female_ratio"):
        gender_source = "province_city_weighted_profile"
        resolved["male_female_ratio"] = province_profile["male_female_ratio"]
    else:
        gender_source = "national_city_weighted_profile"
        resolved["male_female_ratio"] = national_profile.get("male_female_ratio", 105.07)
    return resolved, {"age": age_source, "gender": gender_source}


def clear_generated_agents(
    connection: sqlite3.Connection,
    version: str,
    year: int | None = None,
) -> None:
    if year is None:
        rows = connection.execute(
            "SELECT agent_id FROM synthetic_agents WHERE version = ?", (version,)
        ).fetchall()
    else:
        rows = connection.execute(
            "SELECT agent_id FROM synthetic_agents WHERE year = ?", (year,)
        ).fetchall()
    agent_ids = [row["agent_id"] for row in rows]
    if not agent_ids:
        return
    connection.executemany(
        "DELETE FROM agent_tags WHERE agent_id = ?", [(agent_id,) for agent_id in agent_ids]
    )
    if year is None:
        connection.execute("DELETE FROM synthetic_agents WHERE version = ?", (version,))
    else:
        connection.execute("DELETE FROM synthetic_agents WHERE year = ?", (year,))


def generate_synthetic_agents(
    connection: sqlite3.Connection,
    year: int = 2020,
    version: str = "v2_source_calibrated",
    min_weight: float = 5000.0,
) -> int:
    clear_generated_agents(connection, version, year=year)
    cells = canonical_population_cells(connection, year)
    demographic_context = build_demographic_profile_context(connection, year)
    created_at = datetime.now(timezone.utc).isoformat()
    agent_count = 0
    agent_rows = []
    tag_rows = []
    joint_statistics_records: list[dict[str, Any]] = []
    trait_calibration = get_active_trait_calibration(connection)
    joint_trait_model = get_active_joint_trait_model(connection)
    population_base = get_active_population_base(connection)
    trait_confidence = build_trait_confidence(trait_calibration)
    region_adjustment_cache: dict[str | None, dict[str, Any]] = {}
    city_adjustment_cache: dict[str | None, dict[str, Any]] = {}
    fields = [
        "agent_id",
        "cell_id",
        "country",
        "region_level",
        "province",
        "city",
        "county",
        "year",
        "age_group",
        "gender",
        "urban_rural",
        "education_level",
        "income_band",
        "weight",
        "traits_json",
        "trait_confidence_json",
        "confidence",
        "tags_json",
        "sources_json",
        "lineage_json",
        "trait_calibration_version_id",
        "trait_joint_model_version_id",
        "population_base_version_id",
        "version",
        "created_at",
    ]

    for source_cell in cells:
        cell, profile_sources = resolve_cell_demographic_profile(
            source_cell, demographic_context
        )
        province = cell.get("province")
        city = cell.get("city")
        if province not in region_adjustment_cache:
            region_adjustment_cache[province] = get_region_adjustment(
                connection, province
            )
        if city not in city_adjustment_cache:
            city_adjustment_cache[city] = get_city_tier_adjustment(connection, city)
        region_adjustment = region_adjustment_cache[province]
        city_tier_adjustment = city_adjustment_cache[city]
        combined_adjustment = combine_adjustments(
            region_adjustment,
            city_tier_adjustment,
        )
        candidates: list[dict[str, Any]] = []
        for age_group in AGE_GROUPS:
            age_share = age_group_share(cell, age_group)
            if age_share <= 0:
                continue
            for gender in GENDERS:
                base_share = age_share * gender_share(cell, gender)
                for education_level in EDUCATION_LEVELS:
                    edu_share = education_share(age_group, education_level, cell["urban_rural"])
                    for income_band in INCOME_BANDS:
                        share = base_share * edu_share * income_share(
                            education_level, income_band, cell["urban_rural"]
                        )
                        raw_weight = cell["population"] * share
                        if raw_weight <= 0 or math.isnan(raw_weight):
                            continue
                        candidates.append(
                            {
                                "age_group": age_group,
                                "gender": gender,
                                "education_level": education_level,
                                "income_band": income_band,
                                "raw_weight": raw_weight,
                            }
                        )

        retained = [
            candidate
            for candidate in candidates
            if candidate["raw_weight"] >= min_weight
        ]
        if len(retained) < min(MIN_AGENTS_PER_POPULATION_CELL, len(candidates)):
            retained_keys = {
                (
                    candidate["age_group"],
                    candidate["gender"],
                    candidate["education_level"],
                    candidate["income_band"],
                )
                for candidate in retained
            }
            for candidate in sorted(
                candidates, key=lambda item: item["raw_weight"], reverse=True
            ):
                key = (
                    candidate["age_group"],
                    candidate["gender"],
                    candidate["education_level"],
                    candidate["income_band"],
                )
                if key not in retained_keys:
                    retained.append(candidate)
                    retained_keys.add(key)
                if len(retained) >= min(
                    MIN_AGENTS_PER_POPULATION_CELL, len(candidates)
                ):
                    break
        retained_raw_weight = sum(item["raw_weight"] for item in retained)
        if retained_raw_weight <= 0:
            continue
        normalization_factor = float(cell["population"]) / retained_raw_weight
        balanced_weights = [
            round(item["raw_weight"] * normalization_factor, 3)
            for item in retained
        ]
        residual = round(float(cell["population"]) - sum(balanced_weights), 3)
        if balanced_weights:
            largest_index = max(
                range(len(retained)), key=lambda index: retained[index]["raw_weight"]
            )
            balanced_weights[largest_index] = round(
                balanced_weights[largest_index] + residual, 3
            )

        for candidate, weight in zip(retained, balanced_weights):
            age_group = candidate["age_group"]
            gender = candidate["gender"]
            education_level = candidate["education_level"]
            income_band = candidate["income_band"]
            base_traits = build_traits(
                age_group,
                gender,
                cell["urban_rural"],
                education_level,
                income_band,
            )
            adjusted_traits = apply_trait_adjustment(base_traits, combined_adjustment)
            traits = apply_source_trait_calibration(adjusted_traits, trait_calibration)
            lineage = build_agent_lineage(
                cell,
                age_group,
                region_adjustment,
                city_tier_adjustment,
                combined_adjustment,
                trait_calibration,
            )
            lineage["population_base"] = {
                "population_base_version_id": population_base.get(
                    "population_base_version_id"
                ),
                "demographic_profile_sources": profile_sources,
                "raw_agent_weight": round(candidate["raw_weight"], 3),
                "normalization_factor": round(normalization_factor, 6),
                "source_cell_population": float(cell["population"]),
                "candidate_agents": len(candidates),
                "retained_agents": len(retained),
                "minimum_retained_agents": MIN_AGENTS_PER_POPULATION_CELL,
                "minimum_weight_threshold": min_weight,
            }
            agent_id = stable_id(
                "agent",
                cell["cell_id"],
                age_group,
                gender,
                education_level,
                income_band,
                version,
            )
            agent = {
                "agent_id": agent_id,
                "cell_id": cell["cell_id"],
                "country": cell["country"],
                "region_level": cell["region_level"],
                "province": cell["province"],
                "city": cell["city"],
                "county": cell["county"],
                "year": cell["year"],
                "age_group": age_group,
                "gender": gender,
                "urban_rural": cell["urban_rural"],
                "education_level": education_level,
                "income_band": income_band,
                "weight": weight,
                "traits_json": json.dumps(traits, ensure_ascii=False),
                "trait_confidence_json": json.dumps(
                    trait_confidence, ensure_ascii=False
                ),
                "confidence": aggregate_agent_confidence(trait_confidence),
                "tags_json": "",
                "sources_json": json.dumps([cell["source_file"]], ensure_ascii=False),
                "lineage_json": json.dumps(lineage, ensure_ascii=False),
                "trait_calibration_version_id": trait_calibration.get(
                    "trait_calibration_version_id"
                ),
                "trait_joint_model_version_id": None,
                "population_base_version_id": population_base.get(
                    "population_base_version_id"
                ),
                "version": version,
                "created_at": created_at,
            }
            agent_rows.append(agent)
            agent_count += 1

    if agent_rows and joint_trait_model.get("trait_joint_model_version_id"):
        joint_records = [
            {
                "agent_id": agent["agent_id"],
                "weight": agent["weight"],
                "age_group": agent["age_group"],
                "gender": agent["gender"],
                "urban_rural": agent["urban_rural"],
                "education_level": agent["education_level"],
                "income_band": agent["income_band"],
                "traits": json.loads(agent["traits_json"]),
            }
            for agent in agent_rows
        ]
        transformed_records = apply_joint_trait_model(
            joint_records, joint_trait_model
        )
        joint_statistics_records = transformed_records
        for agent, baseline, transformed in zip(
            agent_rows, joint_records, transformed_records
        ):
            traits = transformed["traits"]
            lineage = json.loads(agent["lineage_json"])
            lineage["joint_trait_model"] = build_joint_trait_lineage(
                baseline["traits"], traits, joint_trait_model
            )
            agent["traits_json"] = json.dumps(traits, ensure_ascii=False)
            agent["lineage_json"] = json.dumps(lineage, ensure_ascii=False)
            agent["trait_joint_model_version_id"] = joint_trait_model[
                "trait_joint_model_version_id"
            ]

    for agent in agent_rows:
        traits = json.loads(agent["traits_json"])
        tags = build_tags(agent, agent, traits)
        agent["tags_json"] = json.dumps(tags, ensure_ascii=False)
        tag_rows.extend((tag, agent["agent_id"]) for tag in tags)

    if agent_rows:
        placeholders = ", ".join("?" for _ in fields)
        update_fields = ", ".join(f"{field}=excluded.{field}" for field in fields[1:])
        connection.executemany(
            f"""
            INSERT INTO synthetic_agents ({", ".join(fields)})
            VALUES ({placeholders})
            ON CONFLICT(agent_id) DO UPDATE SET {update_fields}
            """,
            [tuple(agent[field] for field in fields) for agent in agent_rows],
        )
    if tag_rows:
        connection.executemany(
            "INSERT OR IGNORE INTO agent_tags (tag, agent_id) VALUES (?, ?)",
            tag_rows,
        )
    if joint_statistics_records:
        save_joint_trait_statistics(
            connection,
            joint_trait_model,
            year,
            joint_statistics_records,
        )

    connection.commit()
    return agent_count


def weighted_trait_means(
    connection: sqlite3.Connection,
    year: int = TRAIT_CALIBRATION_REFERENCE_YEAR,
) -> dict[str, float]:
    row = connection.execute(
        """
        SELECT
            SUM(weight) AS total_weight,
            SUM(weight * CAST(json_extract(traits_json, '$.innovation_adoption') AS REAL)) AS innovation_total,
            SUM(weight * CAST(json_extract(traits_json, '$.privacy_concern') AS REAL)) AS privacy_total,
            SUM(weight * CAST(json_extract(traits_json, '$.trust_need') AS REAL)) AS trust_total,
            SUM(weight * CAST(json_extract(traits_json, '$.price_sensitivity') AS REAL)) AS price_total
        FROM synthetic_agents
        WHERE year = ?
        """,
        (year,),
    ).fetchone()
    total_weight = float(row["total_weight"] or 0.0)
    if total_weight <= 0:
        return {}
    return {
        "innovation_adoption": round(float(row["innovation_total"] or 0.0) / total_weight, 6),
        "privacy_concern": round(float(row["privacy_total"] or 0.0) / total_weight, 6),
        "trust_need": round(float(row["trust_total"] or 0.0) / total_weight, 6),
        "price_sensitivity": round(float(row["price_total"] or 0.0) / total_weight, 6),
    }


def migrate_agents_to_active_trait_calibration(
    connection: sqlite3.Connection,
    year: int = TRAIT_CALIBRATION_REFERENCE_YEAR,
) -> dict[str, Any]:
    calibration = get_active_trait_calibration(connection)
    version_id = calibration.get("trait_calibration_version_id")
    if not version_id:
        return {
            "updated_agents": 0,
            "trait_calibration_version_id": None,
            "before_means": weighted_trait_means(connection, year),
            "after_means": weighted_trait_means(connection, year),
        }
    before_means = weighted_trait_means(connection, year)
    rows = connection.execute(
        """
        SELECT a.*, p.source_file AS population_source_file
        FROM synthetic_agents AS a
        JOIN population_cells AS p ON p.cell_id = a.cell_id
        WHERE a.year = ?
          AND COALESCE(a.trait_calibration_version_id, '') != ?
        ORDER BY a.agent_id
        """,
        (year, version_id),
    ).fetchall()
    if not rows:
        return {
            "updated_agents": 0,
            "trait_calibration_version_id": version_id,
            "before_means": before_means,
            "after_means": before_means,
        }

    updates = []
    trait_confidence = build_trait_confidence(calibration)
    overall_confidence = aggregate_agent_confidence(trait_confidence)
    for row in rows:
        base_traits = build_traits(
            row["age_group"],
            row["gender"],
            row["urban_rural"],
            row["education_level"],
            row["income_band"],
        )
        region_values = REGION_ADJUSTMENT_RULES.get(
            row["province"], REGION_ADJUSTMENT_DEFAULT
        )
        region_adjustment = {
            "region_name": row["province"],
            "adjustment": region_values,
            "source_type": "rule_estimate" if row["province"] in REGION_ADJUSTMENT_RULES else "default",
            "confidence": 0.35 if row["province"] in REGION_ADJUSTMENT_RULES else 0.25,
            "note": "MVP province adjustment; not independently survey calibrated.",
        }
        city_tier = CITY_TIER_RULES.get(row["city"], "standard_city")
        city_tier_adjustment = {
            "city_name": row["city"],
            "city_tier": city_tier,
            "adjustment": CITY_TIER_ADJUSTMENTS[city_tier],
            "source_type": "rule_estimate" if row["city"] in CITY_TIER_RULES else "default",
            "confidence": 0.34 if row["city"] in CITY_TIER_RULES else 0.25,
            "note": "MVP city-tier adjustment; not independently survey calibrated.",
        }
        combined_adjustment = combine_adjustments(
            region_adjustment, city_tier_adjustment
        )
        adjusted_traits = apply_trait_adjustment(base_traits, combined_adjustment)
        traits = apply_source_trait_calibration(adjusted_traits, calibration)
        lineage = build_agent_lineage(
            {"source_file": row["population_source_file"]},
            row["age_group"],
            region_adjustment,
            city_tier_adjustment,
            combined_adjustment,
            calibration,
        )
        agent_view = {key: row[key] for key in row.keys()}
        tags = build_tags(row, agent_view, traits)
        updates.append(
            (
                json.dumps(traits, ensure_ascii=False),
                json.dumps(trait_confidence, ensure_ascii=False),
                overall_confidence,
                json.dumps(tags, ensure_ascii=False),
                json.dumps(lineage, ensure_ascii=False),
                version_id,
                row["agent_id"],
            )
        )

    connection.executemany(
        """
        UPDATE synthetic_agents
        SET traits_json = ?, trait_confidence_json = ?, confidence = ?,
            tags_json = ?, lineage_json = ?, trait_calibration_version_id = ?
        WHERE agent_id = ?
        """,
        updates,
    )
    calibrated_tag_names = [
        f"{level}_{trait_name}"
        for trait_name in calibration.get("trait_delta", {})
        for level in ("high", "low")
    ]
    placeholders = ", ".join("?" for _ in calibrated_tag_names)
    connection.execute(
        f"DELETE FROM agent_tags WHERE tag IN ({placeholders})",
        calibrated_tag_names,
    )
    tag_rows = []
    for row in connection.execute(
        "SELECT agent_id, traits_json FROM synthetic_agents"
    ).fetchall():
        traits = json.loads(row["traits_json"])
        for trait_name in calibration.get("trait_delta", {}):
            value = float(traits.get(trait_name, 0.5))
            if value >= 0.65:
                tag_rows.append((f"high_{trait_name}", row["agent_id"]))
            elif value <= 0.35:
                tag_rows.append((f"low_{trait_name}", row["agent_id"]))
    if tag_rows:
        connection.executemany(
            "INSERT OR IGNORE INTO agent_tags (tag, agent_id) VALUES (?, ?)",
            tag_rows,
        )
    connection.commit()
    return {
        "updated_agents": len(rows),
        "trait_calibration_version_id": version_id,
        "before_means": before_means,
        "after_means": weighted_trait_means(connection, year),
        "trait_delta": calibration.get("trait_delta", {}),
    }


def agent_joint_trait_records(
    rows: list[sqlite3.Row],
) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        lineage = json.loads(row["lineage_json"] or "{}")
        prior_joint = lineage.get("joint_trait_model", {}) or {}
        traits = prior_joint.get("pre_joint_traits") or json.loads(
            row["traits_json"]
        )
        records.append(
            {
                "agent_id": row["agent_id"],
                "weight": float(row["weight"]),
                "age_group": row["age_group"],
                "gender": row["gender"],
                "urban_rural": row["urban_rural"],
                "education_level": row["education_level"],
                "income_band": row["income_band"],
                "traits": {
                    name: float(traits[name]) for name in JOINT_TRAIT_NAMES
                },
            }
        )
    return records


def migrate_agents_to_active_joint_trait_model(
    connection: sqlite3.Connection,
    year: int = JOINT_TRAIT_REFERENCE_YEAR,
) -> dict[str, Any]:
    model = get_active_joint_trait_model(connection)
    version_id = model.get("trait_joint_model_version_id")
    counts = connection.execute(
        """
        SELECT COUNT(*) AS total_agents,
               SUM(CASE WHEN trait_joint_model_version_id = ? THEN 0 ELSE 1 END)
                   AS stale_agents
        FROM synthetic_agents
        WHERE year = ?
        """,
        (version_id, year),
    ).fetchone()
    total_agents = int(counts["total_agents"] or 0)
    stale_count = int(counts["stale_agents"] or 0)
    if not version_id or total_agents == 0:
        empty_statistics = weighted_trait_statistics([])
        return {
            "updated_agents": 0,
            "trait_joint_model_version_id": version_id,
            "before_statistics": empty_statistics,
            "after_statistics": empty_statistics,
        }
    if stale_count == 0:
        saved = get_saved_joint_trait_statistics(connection, version_id, year)
        if saved is None:
            statistic_rows = connection.execute(
                """
                SELECT agent_id, weight, age_group, gender, urban_rural,
                       education_level, income_band, traits_json
                FROM synthetic_agents
                WHERE year = ?
                """,
                (year,),
            ).fetchall()
            statistic_records = [
                {
                    "agent_id": row["agent_id"],
                    "weight": float(row["weight"]),
                    "age_group": row["age_group"],
                    "gender": row["gender"],
                    "urban_rural": row["urban_rural"],
                    "education_level": row["education_level"],
                    "income_band": row["income_band"],
                    "traits": json.loads(row["traits_json"]),
                }
                for row in statistic_rows
            ]
            saved = save_joint_trait_statistics(
                connection, model, year, statistic_records
            )
            connection.commit()
        return {
            "updated_agents": 0,
            "trait_joint_model_version_id": version_id,
            "before_statistics": saved["statistics"],
            "after_statistics": saved["statistics"],
            "statistics_snapshot": saved,
        }

    rows = connection.execute(
        """
        SELECT *
        FROM synthetic_agents
        WHERE year = ?
        ORDER BY agent_id
        """,
        (year,),
    ).fetchall()
    current_records = [
        {
            "agent_id": row["agent_id"],
            "weight": float(row["weight"]),
            "traits": json.loads(row["traits_json"]),
        }
        for row in rows
    ]
    before_statistics = weighted_trait_statistics(current_records)
    stale_agent_ids = {
        row["agent_id"]
        for row in rows
        if (row["trait_joint_model_version_id"] or "") != version_id
    }
    baseline_records = agent_joint_trait_records(rows)
    transformed_records = apply_joint_trait_model(baseline_records, model)
    baseline_by_id = {
        record["agent_id"]: record for record in baseline_records
    }
    transformed_by_id = {
        record["agent_id"]: record for record in transformed_records
    }
    updates = []
    for row in rows:
        if row["agent_id"] not in stale_agent_ids:
            continue
        baseline = baseline_by_id[row["agent_id"]]
        traits = transformed_by_id[row["agent_id"]]["traits"]
        lineage = json.loads(row["lineage_json"] or "{}")
        lineage["joint_trait_model"] = build_joint_trait_lineage(
            baseline["traits"], traits, model
        )
        agent_view = {key: row[key] for key in row.keys()}
        tags = build_tags(row, agent_view, traits)
        updates.append(
            (
                json.dumps(traits, ensure_ascii=False),
                json.dumps(tags, ensure_ascii=False),
                json.dumps(lineage, ensure_ascii=False),
                version_id,
                row["agent_id"],
            )
        )

    connection.executemany(
        """
        UPDATE synthetic_agents
        SET traits_json = ?, tags_json = ?, lineage_json = ?,
            trait_joint_model_version_id = ?
        WHERE agent_id = ?
        """,
        updates,
    )
    trait_tag_names = [
        f"{level}_{trait_name}"
        for trait_name in JOINT_TRAIT_NAMES
        for level in ("high", "low")
    ]
    placeholders = ", ".join("?" for _ in trait_tag_names)
    connection.execute(
        f"""
        DELETE FROM agent_tags
        WHERE tag IN ({placeholders})
          AND agent_id IN (
              SELECT agent_id FROM synthetic_agents WHERE year = ?
          )
        """,
        [*trait_tag_names, year],
    )
    tag_rows = []
    for row in connection.execute(
        "SELECT agent_id, traits_json FROM synthetic_agents WHERE year = ?",
        (year,),
    ).fetchall():
        traits = json.loads(row["traits_json"])
        for trait_name in JOINT_TRAIT_NAMES:
            value = float(traits[trait_name])
            if value >= 0.65:
                tag_rows.append((f"high_{trait_name}", row["agent_id"]))
            elif value <= 0.35:
                tag_rows.append((f"low_{trait_name}", row["agent_id"]))
    if tag_rows:
        connection.executemany(
            "INSERT OR IGNORE INTO agent_tags (tag, agent_id) VALUES (?, ?)",
            tag_rows,
        )
    connection.commit()
    after_rows = connection.execute(
        """
        SELECT agent_id, weight, age_group, gender, urban_rural,
               education_level, income_band, traits_json
        FROM synthetic_agents
        WHERE year = ?
        """,
        (year,),
    ).fetchall()
    after_records = [
        {
            "agent_id": row["agent_id"],
            "weight": float(row["weight"]),
            "age_group": row["age_group"],
            "gender": row["gender"],
            "urban_rural": row["urban_rural"],
            "education_level": row["education_level"],
            "income_band": row["income_band"],
            "traits": json.loads(row["traits_json"]),
        }
        for row in after_rows
    ]
    statistics_snapshot = save_joint_trait_statistics(
        connection, model, year, after_records
    )
    connection.commit()
    return {
        "updated_agents": len(updates),
        "trait_joint_model_version_id": version_id,
        "before_statistics": before_statistics,
        "after_statistics": statistics_snapshot["statistics"],
        "statistics_snapshot": statistics_snapshot,
        "model": model,
    }


def save_joint_trait_statistics(
    connection: sqlite3.Connection,
    model: dict[str, Any],
    year: int,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    statistics = weighted_trait_statistics(records)
    residual_correlations = weighted_residual_correlations(records)
    total_weight = sum(float(record["weight"]) for record in records)
    computed_at = datetime.now(timezone.utc).isoformat()
    connection.execute(
        """
        INSERT INTO trait_joint_statistics (
            trait_joint_model_version_id, reference_year, agent_count,
            total_weight, statistics_json, residual_correlations_json,
            computed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(trait_joint_model_version_id, reference_year) DO UPDATE SET
            agent_count = excluded.agent_count,
            total_weight = excluded.total_weight,
            statistics_json = excluded.statistics_json,
            residual_correlations_json = excluded.residual_correlations_json,
            computed_at = excluded.computed_at
        """,
        (
            model["trait_joint_model_version_id"],
            year,
            len(records),
            total_weight,
            json.dumps(statistics, ensure_ascii=False),
            json.dumps(residual_correlations, ensure_ascii=False),
            computed_at,
        ),
    )
    return {
        "trait_joint_model_version_id": model[
            "trait_joint_model_version_id"
        ],
        "reference_year": year,
        "agent_count": len(records),
        "total_weight": round(total_weight, 3),
        "statistics": statistics,
        "residual_correlations": residual_correlations,
        "computed_at": computed_at,
    }


def get_saved_joint_trait_statistics(
    connection: sqlite3.Connection,
    version_id: str | None,
    year: int,
) -> dict[str, Any] | None:
    if not version_id:
        return None
    row = connection.execute(
        """
        SELECT *
        FROM trait_joint_statistics
        WHERE trait_joint_model_version_id = ? AND reference_year = ?
        """,
        (version_id, year),
    ).fetchone()
    if row is None:
        return None
    return {
        "trait_joint_model_version_id": row[
            "trait_joint_model_version_id"
        ],
        "reference_year": row["reference_year"],
        "agent_count": row["agent_count"],
        "total_weight": row["total_weight"],
        "statistics": json.loads(row["statistics_json"]),
        "residual_correlations": json.loads(
            row["residual_correlations_json"]
        ),
        "computed_at": row["computed_at"],
    }


def get_joint_trait_model_overview(
    connection: sqlite3.Connection,
    year: int = JOINT_TRAIT_REFERENCE_YEAR,
) -> dict[str, Any]:
    model = get_active_joint_trait_model(connection)
    version_id = model.get("trait_joint_model_version_id")
    counts = connection.execute(
        """
        SELECT COUNT(*) AS total_agents,
               SUM(CASE WHEN trait_joint_model_version_id = ? THEN 1 ELSE 0 END)
                   AS applied_agents
        FROM synthetic_agents
        WHERE year = ?
        """,
        (version_id, year),
    ).fetchone()
    total_agents = int(counts["total_agents"] or 0)
    applied_agents = int(counts["applied_agents"] or 0)
    saved_statistics = get_saved_joint_trait_statistics(
        connection, version_id, year
    )
    target_pairs = []
    names = model.get("trait_names", [])
    matrix = model.get("correlation_matrix", [])
    for left_index, left in enumerate(names):
        for right_index in range(left_index + 1, len(names)):
            target_pairs.append(
                {
                    "left_trait": left,
                    "right_trait": names[right_index],
                    "target_residual_correlation": float(
                        matrix[left_index][right_index]
                    ),
                }
            )
    return {
        "active_model": model,
        "application": {
            "applied_agents": applied_agents,
            "total_agents": total_agents,
            "coverage": (
                round(applied_agents / total_agents, 4)
                if total_agents
                else 0.0
            ),
        },
        "target_pairs": target_pairs,
        "current_statistics": (
            saved_statistics.get("statistics", {})
            if saved_statistics
            else {}
        ),
        "current_residual_correlations": (
            saved_statistics.get("residual_correlations", {})
            if saved_statistics
            else {}
        ),
        "statistics_snapshot": saved_statistics,
        "interpretation": (
            "The matrix controls within-demographic residual relationships. "
            "Current whole-population correlations also include real demographic, "
            "regional and city composition effects."
        ),
        "scientific_boundary": (
            "This version is a low-confidence structural prior, not a fitted China "
            "joint distribution. It improves synthetic diversity and removes mechanical "
            "rule coupling, but requires licensed joint microdata and held-out outcomes "
            "before predictive claims."
        ),
    }


def get_database_summary(connection: sqlite3.Connection) -> dict[str, Any]:
    population_base = get_active_population_base(connection)
    reference_year = int(
        population_base.get("reference_year") or POPULATION_BASE_REFERENCE_YEAR
    )
    cell_count = connection.execute("SELECT COUNT(*) FROM population_cells").fetchone()[0]
    agent_count = connection.execute("SELECT COUNT(*) FROM synthetic_agents").fetchone()[0]
    raw_layer_weight = connection.execute(
        "SELECT COALESCE(SUM(weight), 0) FROM synthetic_agents"
    ).fetchone()[0]
    canonical_weight = connection.execute(
        """
        SELECT COALESCE(SUM(weight), 0)
        FROM synthetic_agents
        WHERE year = ? AND region_level = 'county' AND urban_rural = 'total'
        """,
        (reference_year,),
    ).fetchone()[0]
    years = [
        row["year"]
        for row in connection.execute(
            "SELECT DISTINCT year FROM population_cells ORDER BY year"
        ).fetchall()
    ]
    return {
        "population_cells": cell_count,
        "synthetic_agents": agent_count,
        "total_agent_weight": round(canonical_weight or 0.0, 3),
        "raw_multi_layer_agent_weight": round(raw_layer_weight or 0.0, 3),
        "population_base_version_id": population_base.get("population_base_version_id"),
        "years": years,
    }


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def get_cohort_options(connection: sqlite3.Connection) -> dict[str, Any]:
    def distinct_values(column: str) -> list[Any]:
        rows = connection.execute(
            f"""
            SELECT DISTINCT {column} AS value
            FROM population_cells
            WHERE country = ? AND {column} IS NOT NULL AND {column} != ''
            ORDER BY value
            """,
            (DEFAULT_COUNTRY,),
        ).fetchall()
        return [row["value"] for row in rows]

    agent_years = [
        row["value"]
        for row in connection.execute(
            "SELECT DISTINCT year AS value FROM synthetic_agents ORDER BY year"
        ).fetchall()
    ]

    return {
        "years": agent_years,
        "region_levels": ["city", "county"],
        "provinces": distinct_values("province"),
        "cities": distinct_values("city"),
        "counties": distinct_values("county"),
        "age_groups": list(AGE_GROUPS),
        "genders": list(GENDERS),
        "urban_rural": ["rural", "total", "urban"],
        "education_levels": list(EDUCATION_LEVELS),
        "income_bands": list(INCOME_BANDS),
        "traits": [
            "risk_aversion",
            "price_sensitivity",
            "privacy_concern",
            "innovation_adoption",
            "trust_need",
            "social_influence",
        ],
        "trait_standards": TRAIT_FILTER_STANDARDS,
    }


def get_location_options(
    connection: sqlite3.Connection,
    province: str | None = None,
    city: str | None = None,
) -> dict[str, Any]:
    provinces = [
        row["value"]
        for row in connection.execute(
            """
            SELECT DISTINCT province AS value
            FROM population_cells
            WHERE country = ? AND province IS NOT NULL AND province != ''
            ORDER BY province
            """,
            (DEFAULT_COUNTRY,),
        ).fetchall()
    ]
    cities: list[str] = []
    counties: list[str] = []
    effective_city = city
    if province:
        cities = [
            row["value"]
            for row in connection.execute(
                """
                SELECT DISTINCT city AS value
                FROM population_cells
                WHERE country = ? AND province = ? AND city IS NOT NULL AND city != ''
                ORDER BY city
                """,
                (DEFAULT_COUNTRY, province),
            ).fetchall()
        ]
        if province in DIRECT_ADMIN_MUNICIPALITIES:
            cities = [province]
            effective_city = city or province
    if province and effective_city:
        if province in DIRECT_ADMIN_MUNICIPALITIES:
            county_where = "country = ? AND province = ? AND (city = ? OR city IS NULL OR city = '')"
        else:
            county_where = "country = ? AND province = ? AND city = ?"
        counties = [
            row["value"]
            for row in connection.execute(
                f"""
                SELECT DISTINCT county AS value
                FROM population_cells
                WHERE {county_where}
                  AND county IS NOT NULL AND county != ''
                ORDER BY county
                """,
                (DEFAULT_COUNTRY, province, effective_city),
            ).fetchall()
        ]
    return {
        "selected_province": province,
        "selected_city": effective_city,
        "provinces": provinces,
        "cities": cities,
        "counties": counties,
    }


def get_trait_sources(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM trait_sources ORDER BY trait_name"
    ).fetchall()
    active_measurements = {
        row["trait_name"]: row
        for row in connection.execute(
            "SELECT * FROM trait_measurements WHERE status = 'active'"
        ).fetchall()
    }
    sources = [
        {
            "trait_name": row["trait_name"],
            "source_type": row["source_type"],
            "inputs": json.loads(row["inputs_json"]),
            "confidence": row["confidence"],
            "note": row["note"],
            "measurement_id": (
                active_measurements[row["trait_name"]]["measurement_id"]
                if row["trait_name"] in active_measurements
                else None
            ),
            "measurement_status": (
                "active" if row["trait_name"] in active_measurements else "not_calibrated"
            ),
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]
    return sources


def get_trait_calibration_overview(connection: sqlite3.Connection) -> dict[str, Any]:
    calibration = get_active_trait_calibration(connection)
    joint_model = get_active_joint_trait_model(connection)
    saved_joint_statistics = get_saved_joint_trait_statistics(
        connection,
        joint_model.get("trait_joint_model_version_id"),
        JOINT_TRAIT_REFERENCE_YEAR,
    )
    measurement_rows = connection.execute(
        """
        SELECT m.*, s.name AS source_name, s.publisher, s.url, s.source_year,
               s.license, s.commercial_use, s.redistributable,
               s.representativeness, s.citation
        FROM trait_measurements AS m
        JOIN trait_source_catalog AS s ON s.source_id = m.source_id
        ORDER BY m.status DESC, m.trait_name
        """
    ).fetchall()
    measurements = [
        {
            "measurement_id": row["measurement_id"],
            "source_id": row["source_id"],
            "source_name": row["source_name"],
            "publisher": row["publisher"],
            "url": row["url"],
            "source_year": row["source_year"],
            "trait_name": row["trait_name"],
            "measurement_type": row["measurement_type"],
            "raw_value": row["raw_value"],
            "normalized_value": row["normalized_value"],
            "sample_size": row["sample_size"],
            "geography": row["geography"],
            "segment": json.loads(row["segment_json"]),
            "variables": json.loads(row["variables_json"]),
            "normalization_method": row["normalization_method"],
            "mapping_weight": row["mapping_weight"],
            "confidence": row["confidence"],
            "status": row["status"],
            "note": row["note"],
            "license": row["license"],
            "commercial_use": row["commercial_use"],
            "redistributable": bool(row["redistributable"]),
            "representativeness": row["representativeness"],
            "citation": row["citation"],
        }
        for row in measurement_rows
    ]
    source_rows = connection.execute(
        "SELECT * FROM trait_source_catalog ORDER BY status, name"
    ).fetchall()
    sources = [
        {
            "source_id": row["source_id"],
            "name": row["name"],
            "publisher": row["publisher"],
            "url": row["url"],
            "source_year": row["source_year"],
            "geography": row["geography"],
            "sample_size": row["sample_size"],
            "methodology": row["methodology"],
            "license": row["license"],
            "access_type": row["access_type"],
            "commercial_use": row["commercial_use"],
            "redistributable": bool(row["redistributable"]),
            "representativeness": row["representativeness"],
            "status": row["status"],
            "citation": row["citation"],
            "note": row["note"],
        }
        for row in source_rows
    ]
    total_agents = int(
        connection.execute("SELECT COUNT(*) FROM synthetic_agents").fetchone()[0]
    )
    applied_agents = int(
        connection.execute(
            "SELECT COUNT(*) FROM synthetic_agents WHERE trait_calibration_version_id = ?",
            (calibration.get("trait_calibration_version_id"),),
        ).fetchone()[0]
        if calibration.get("trait_calibration_version_id")
        else 0
    )
    calibrated_traits = sorted(calibration.get("trait_delta", {}))
    return {
        "active_calibration": calibration,
        "calibrated_traits": calibrated_traits,
        "pending_traits": sorted(set(TRAIT_SOURCE_DEFINITIONS) - set(calibrated_traits)),
        "measurements": measurements,
        "sources": sources,
        "application": {
            "applied_agents": applied_agents,
            "total_agents": total_agents,
            "coverage": round(applied_agents / total_agents, 4) if total_agents else 0.0,
        },
        "current_weighted_means": (
            saved_joint_statistics.get("statistics", {}).get("means", {})
            if saved_joint_statistics
            else weighted_trait_means(connection)
        ),
        "joint_distribution": get_joint_trait_model_overview(connection),
        "interpretation": (
            "Active survey measurements are conservative national proxies. They shift the model mean while preserving demographic, region and city variation."
        ),
    }


def get_cohort_metadata(connection: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    row = connection.execute(
        """
        SELECT
            (SELECT json_group_array(json_object(
                'trait_name', trait_name,
                'source_type', source_type,
                'inputs_json', inputs_json,
                'confidence', confidence,
                'note', note,
                'updated_at', updated_at
            )) FROM trait_sources) AS trait_sources_json,
            (SELECT json_group_array(json_object(
                'region_name', region_name,
                'adjustment_json', adjustment_json,
                'source_type', source_type,
                'confidence', confidence,
                'note', note,
                'updated_at', updated_at
            )) FROM region_adjustments) AS region_adjustments_json,
            (SELECT json_group_array(json_object(
                'city_name', city_name,
                'city_tier', city_tier,
                'adjustment_json', adjustment_json,
                'source_type', source_type,
                'confidence', confidence,
                'note', note,
                'updated_at', updated_at
            )) FROM city_tier_adjustments) AS city_adjustments_json
        """
    ).fetchone()
    trait_sources = json.loads(row["trait_sources_json"] or "[]")
    region_adjustments = json.loads(row["region_adjustments_json"] or "[]")
    city_adjustments = json.loads(row["city_adjustments_json"] or "[]")
    for item in trait_sources:
        item["inputs"] = json.loads(item.pop("inputs_json"))
    for item in region_adjustments:
        item["adjustment"] = json.loads(item.pop("adjustment_json"))
    for item in city_adjustments:
        item["adjustment"] = json.loads(item.pop("adjustment_json"))
    return {
        "trait_sources": trait_sources,
        "region_adjustments": region_adjustments,
        "city_adjustments": city_adjustments,
    }


def get_region_adjustments(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM region_adjustments ORDER BY region_name"
    ).fetchall()
    return [
        {
            "region_name": row["region_name"],
            "adjustment": json.loads(row["adjustment_json"]),
            "source_type": row["source_type"],
            "confidence": row["confidence"],
            "note": row["note"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def get_city_tier_adjustments(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = connection.execute(
        "SELECT * FROM city_tier_adjustments ORDER BY city_tier, city_name"
    ).fetchall()
    return [
        {
            "city_name": row["city_name"],
            "city_tier": row["city_tier"],
            "adjustment": json.loads(row["adjustment_json"]),
            "source_type": row["source_type"],
            "confidence": row["confidence"],
            "note": row["note"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def resolve_population_scope(filters: dict[str, Any]) -> dict[str, Any]:
    requested_urban_rural = filters.get("urban_rural")
    if filters.get("county"):
        scope_key = "county_total"
        region_level = "county"
        effective_urban_rural = "total"
    elif filters.get("city"):
        region_level = "city"
        if requested_urban_rural in {"urban", "rural"}:
            scope_key = f"city_{requested_urban_rural}"
            effective_urban_rural = requested_urban_rural
        else:
            scope_key = "city_urban_plus_rural_or_total_fallback"
            effective_urban_rural = None
    elif requested_urban_rural in {"urban", "rural"}:
        scope_key = f"city_{requested_urban_rural}"
        region_level = "city"
        effective_urban_rural = requested_urban_rural
    else:
        scope_key = "county_total"
        region_level = "county"
        effective_urban_rural = "total"
    return {
        "scope_key": scope_key,
        "region_level": region_level,
        "requested_urban_rural": requested_urban_rural,
        "effective_urban_rural": effective_urban_rural,
        "overlap_prevented": True,
    }


def apply_population_scope(filters: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    effective = dict(filters)
    scope = resolve_population_scope(effective)
    effective["region_level"] = scope["region_level"]
    if scope["effective_urban_rural"] is None:
        effective.pop("urban_rural", None)
    else:
        effective["urban_rural"] = scope["effective_urban_rural"]
    return effective, scope


def geography_matches(row: sqlite3.Row, filters: dict[str, Any]) -> bool:
    if filters.get("country") and row["country"] != filters["country"]:
        return False
    if filters.get("province") and row["province"] != filters["province"]:
        return False
    if filters.get("city"):
        city = filters["city"]
        if (
            city in DIRECT_ADMIN_MUNICIPALITIES
            and filters.get("province") == city
        ):
            if row["city"] not in {city, None, ""}:
                return False
        elif row["city"] != city:
            return False
    if filters.get("county") and row["county"] != filters["county"]:
        return False
    return True


def population_scope_where(
    filters: dict[str, Any],
    scope: dict[str, Any],
) -> tuple[str, list[Any]]:
    where_parts = ["year = ?", "region_level = ?"]
    params: list[Any] = [int(filters.get("year") or POPULATION_BASE_REFERENCE_YEAR), scope["region_level"]]
    effective_urban_rural = scope.get("effective_urban_rural")
    if effective_urban_rural:
        where_parts.append("urban_rural = ?")
        params.append(effective_urban_rural)
    for field in ("country", "province"):
        value = filters.get(field)
        if value not in (None, ""):
            where_parts.append(f"{field} = ?")
            params.append(value)
    city = filters.get("city")
    if city not in (None, ""):
        if city in DIRECT_ADMIN_MUNICIPALITIES and filters.get("province") == city:
            where_parts.append("(city = ? OR city IS NULL OR city = '')")
        else:
            where_parts.append("city = ?")
        params.append(city)
    county = filters.get("county")
    if county not in (None, ""):
        where_parts.append("county = ?")
        params.append(county)
    return " AND ".join(where_parts), params


def reference_population_for_scope(
    connection: sqlite3.Connection,
    filters: dict[str, Any],
    scope: dict[str, Any],
    source_population: float,
) -> float:
    year = int(filters.get("year") or POPULATION_BASE_REFERENCE_YEAR)
    where_parts = ["year = ?", "population > 0"]
    params: list[Any] = [year]
    for field in ("country", "province"):
        value = filters.get(field)
        if value not in (None, ""):
            where_parts.append(f"{field} = ?")
            params.append(value)
    city = filters.get("city")
    if city not in (None, ""):
        if city in DIRECT_ADMIN_MUNICIPALITIES and filters.get("province") == city:
            where_parts.append("(city = ? OR city IS NULL OR city = '')")
        else:
            where_parts.append("city = ?")
        params.append(city)
    county = filters.get("county")
    if county not in (None, ""):
        where_parts.extend(["region_level = 'county'", "urban_rural = 'total'", "county = ?"])
        params.append(county)
    elif scope.get("requested_urban_rural") in {"urban", "rural"}:
        where_parts.extend(["region_level = 'city'", "urban_rural = ?"])
        params.append(scope["requested_urban_rural"])
    else:
        where_parts.extend(["region_level = 'city'", "urban_rural = 'total'"])
    row = connection.execute(
        f"SELECT COALESCE(SUM(population), 0) AS population FROM population_cells WHERE {' AND '.join(where_parts)}",
        params,
    ).fetchone()
    reference = float(row["population"] or 0.0)
    return reference if reference > 0 else source_population


def build_population_basis(
    connection: sqlite3.Connection,
    filters: dict[str, Any],
    scope: dict[str, Any],
    selected_weight: float,
) -> dict[str, Any]:
    year = int(filters.get("year") or POPULATION_BASE_REFERENCE_YEAR)
    source_cells = [
        row
        for row in canonical_population_cells(connection, year)
        if row["region_level"] == scope["region_level"]
        and (
            scope.get("effective_urban_rural") is None
            or row["urban_rural"] == scope["effective_urban_rural"]
        )
        and geography_matches(row, filters)
    ]
    source_population = sum(float(row["population"] or 0.0) for row in source_cells)
    reference_population = reference_population_for_scope(
        connection, filters, scope, source_population
    )
    where_sql, params = population_scope_where(filters, scope)
    active = get_active_population_base(connection)
    version_id = active.get("population_base_version_id")
    versioned_count = int(
        connection.execute(
            "SELECT COUNT(*) FROM synthetic_agents WHERE population_base_version_id = ?",
            (version_id,),
        ).fetchone()[0]
        if version_id
        else 0
    )
    version_sql = ""
    if versioned_count:
        version_sql = " AND population_base_version_id = ?"
        params.append(version_id)
    agent_row = connection.execute(
        f"""
        SELECT COALESCE(SUM(weight), 0) AS weight,
               COUNT(DISTINCT cell_id) AS represented_cells
        FROM synthetic_agents
        WHERE {where_sql}{version_sql}
        """,
        params,
    ).fetchone()
    agent_universe_weight = float(agent_row["weight"] or 0.0)
    represented_cells = int(agent_row["represented_cells"] or 0)
    geography_coverage = (
        source_population / reference_population if reference_population > 0 else 0.0
    )
    generation_coverage = (
        agent_universe_weight / source_population if source_population > 0 else 0.0
    )
    selection_share = (
        selected_weight / agent_universe_weight if agent_universe_weight > 0 else 0.0
    )
    warnings = []
    if scope["region_level"] == "county" and scope.get("requested_urban_rural") in {"urban", "rural"}:
        warnings.append(
            "County source data has total population only; the requested urban/rural value was replaced with total."
        )
    if reference_population > 0 and geography_coverage < 0.99:
        warnings.append(
            "Detailed canonical cells do not fully cover the city-total census reference; read geography coverage with the result."
        )
    if source_population > 0 and abs(generation_coverage - 1.0) > 0.005:
        warnings.append(
            "Agent weights do not fully reconcile to canonical source cells; rebuild the active population base."
        )
    return {
        **active,
        **scope,
        "data_year": year,
        "source_files": sorted({str(row["source_file"]) for row in source_cells}),
        "source_cell_count": len(source_cells),
        "represented_cell_count": represented_cells,
        "reference_population": round(reference_population, 3),
        "canonical_source_population": round(source_population, 3),
        "agent_universe_weight": round(agent_universe_weight, 3),
        "selected_population": round(selected_weight, 3),
        "geography_coverage": round(geography_coverage, 4),
        "agent_generation_coverage": round(generation_coverage, 4),
        "agent_generation_error": round(agent_universe_weight - source_population, 3),
        "selection_share": round(selection_share, 4),
        "warnings": warnings,
        "interpretation": (
            "The Cohort uses one canonical geographic layer, so city and county representations are never added together."
        ),
    }


def query_cohort(connection: sqlite3.Connection, filters: dict[str, Any]) -> dict[str, Any]:
    requested_filters = dict(filters)
    filters, population_scope = apply_population_scope(filters)
    where_parts = []
    params: list[Any] = []
    simple_fields = [
        "country",
        "region_level",
        "year",
        "age_group",
        "gender",
        "urban_rural",
        "education_level",
        "income_band",
        "version",
    ]

    for field in simple_fields:
        value = filters.get(field)
        if value in (None, ""):
            continue
        where_parts.append(f"{field} = ?")
        params.append(value)

    for field in ("province", "city", "county"):
        value = filters.get(field)
        if value in (None, ""):
            continue
        if (
            field == "city"
            and value in DIRECT_ADMIN_MUNICIPALITIES
            and filters.get("province") == value
        ):
            where_parts.append("(city = ? OR city IS NULL OR city = '')")
            params.append(value)
        else:
            where_parts.append(f"{field} = ?")
            params.append(value)

    min_weight = filters.get("min_weight")
    if min_weight not in (None, ""):
        where_parts.append("weight >= ?")
        params.append(float(min_weight))

    tag_values = [tag for tag in filters.get("tags", []) if tag]
    for tag in tag_values:
        where_parts.append(
            """
            EXISTS (
                SELECT 1 FROM agent_tags
                WHERE agent_tags.agent_id = synthetic_agents.agent_id
                    AND agent_tags.tag = ?
            )
            """
        )
        params.append(tag)

    trait_filters = filters.get("traits") or {}
    append_trait_filter_sql(where_parts, params, trait_filters)
    where_sql = " AND ".join(where_parts) if where_parts else "1 = 1"
    limit = int(filters.get("limit") or 20)
    limit = min(max(limit, 1), 100)

    rows = connection.execute(
        f"""
        SELECT *
        FROM synthetic_agents
        WHERE {where_sql}
        ORDER BY weight DESC
        """,
        params,
    ).fetchall()

    matched = list(rows)

    total_weight = sum(row["weight"] for row in matched)
    average_traits = calculate_average_traits(matched, total_weight)
    confidence_summary = calculate_confidence_summary(matched, total_weight)
    distributions = {
        "age_group": weighted_distribution(matched, "age_group", total_weight),
        "gender": weighted_distribution(matched, "gender", total_weight),
        "urban_rural": weighted_distribution(matched, "urban_rural", total_weight),
        "education_level": weighted_distribution(matched, "education_level", total_weight),
        "income_band": weighted_distribution(matched, "income_band", total_weight),
        "province": weighted_distribution(matched, "province", total_weight, limit=8),
    }
    top_tags = calculate_top_tags(matched, limit=12)
    sample_agents = [serialize_agent(row) for row in matched[:limit]]
    lightweight_candidates = [sampling_agent_view(row) for row in matched]
    selected_candidate_views = weighted_stratified_sample(
        lightweight_candidates,
        min(len(lightweight_candidates), SAMPLING_CANDIDATE_LIMIT),
        seed="cohort-candidate-pool-v1",
        filters=filters,
    )
    selected_candidate_ids = {
        str(agent["agent_id"]) for agent in selected_candidate_views
    }
    serialized_candidates_by_id = {
        str(row["agent_id"]): serialize_agent(row)
        for row in matched
        if str(row["agent_id"]) in selected_candidate_ids
    }
    sampling_candidates = [
        serialized_candidates_by_id[str(agent["agent_id"])]
        for agent in selected_candidate_views
    ]
    sampling_summary = summarize_sampling_pool(sampling_candidates, filters)
    metadata = get_cohort_metadata(connection)
    trait_calibration = get_active_trait_calibration(connection)
    joint_trait_model = get_active_joint_trait_model(connection)
    population_basis = build_population_basis(
        connection, filters, population_scope, total_weight
    )

    return {
        "matched_agents": len(matched),
        "retained_parent_agents": len(sampling_candidates),
        "available_behavioral_personas": len(sampling_candidates) * len(BEHAVIORAL_PERSONAS),
        "total_weight": round(total_weight, 3),
        "average_traits": average_traits,
        "confidence_summary": confidence_summary,
        "trait_sources": metadata["trait_sources"],
        "trait_calibration": trait_calibration,
        "joint_trait_model": {
            "trait_joint_model_version_id": joint_trait_model.get(
                "trait_joint_model_version_id"
            ),
            "method": joint_trait_model.get("method"),
            "evidence_level": joint_trait_model.get("evidence_level"),
            "confidence": joint_trait_model.get("confidence"),
            "group_fields": joint_trait_model.get("group_fields", []),
            "baseline_retention": joint_trait_model.get("baseline_retention"),
            "note": joint_trait_model.get("note"),
        },
        "population_basis": population_basis,
        "region_adjustments": summarize_region_adjustments(
            matched, metadata["region_adjustments"]
        ),
        "city_tier_adjustments": summarize_city_tier_adjustments(
            matched, metadata["city_adjustments"]
        ),
        "distributions": distributions,
        "top_tags": top_tags,
        "sample_agents": sample_agents,
        "sampling_candidates": sampling_candidates,
        "sampling_summary": sampling_summary,
        "applied_filters": compact_filters(filters),
        "requested_filters": compact_filters(requested_filters),
        "diagnostics": build_cohort_diagnostics(connection, filters, len(matched)),
    }


def build_cohort_diagnostics(
    connection: sqlite3.Connection,
    filters: dict[str, Any],
    matched_count: int | None = None,
) -> dict[str, Any]:
    if matched_count and matched_count > 0:
        return {
            "steps": [
                {
                    "label": "final_match",
                    "value": compact_filters(filters),
                    "count": matched_count,
                }
            ],
            "suggestions": [],
        }
    base_count = connection.execute("SELECT COUNT(*) FROM synthetic_agents").fetchone()[0]
    steps = [{"label": "all_agents", "count": base_count}]
    active_filters = []

    ordered_fields = [
        "country",
        "year",
        "province",
        "city",
        "county",
        "region_level",
        "age_group",
        "gender",
        "urban_rural",
        "education_level",
        "income_band",
        "version",
        "min_weight",
    ]
    for field in ordered_fields:
        value = filters.get(field)
        if value in (None, ""):
            continue
        active_filters.append((field, value))
        count = count_agents_for_filters(connection, active_filters, {})
        steps.append({"label": field, "value": value, "count": count})

    trait_filters = filters.get("traits") or {}
    active_trait_filters: dict[str, Any] = {}
    for trait_name, bounds in trait_filters.items():
        if not isinstance(bounds, dict):
            continue
        if bounds.get("gte") in (None, "") and bounds.get("lte") in (None, ""):
            continue
        active_trait_filters[trait_name] = bounds
        count = count_agents_for_filters(connection, active_filters, active_trait_filters)
        steps.append({"label": f"trait:{trait_name}", "value": bounds, "count": count})

    suggestions = build_no_match_suggestions(steps, filters)
    return {"steps": steps, "suggestions": suggestions}


def count_agents_for_filters(
    connection: sqlite3.Connection,
    active_filters: list[tuple[str, Any]],
    trait_filters: dict[str, Any],
) -> int:
    where_parts = []
    params: list[Any] = []
    active_values = dict(active_filters)
    for field, value in active_filters:
        if field in {"province", "city", "county"}:
            if (
                field == "city"
                and value in DIRECT_ADMIN_MUNICIPALITIES
                and active_values.get("province") == value
            ):
                where_parts.append("(city = ? OR city IS NULL OR city = '')")
                params.append(value)
            else:
                where_parts.append(f"{field} = ?")
                params.append(value)
        elif field == "min_weight":
            where_parts.append("weight >= ?")
            params.append(float(value))
        else:
            where_parts.append(f"{field} = ?")
            params.append(value)
    append_trait_filter_sql(where_parts, params, trait_filters)
    where_sql = " AND ".join(where_parts) if where_parts else "1 = 1"
    return int(
        connection.execute(
            f"SELECT COUNT(*) FROM synthetic_agents WHERE {where_sql}",
            params,
        ).fetchone()[0]
    )


def append_trait_filter_sql(
    where_parts: list[str],
    params: list[Any],
    trait_filters: dict[str, Any],
) -> None:
    for trait_name, bounds in trait_filters.items():
        if not isinstance(bounds, dict):
            continue
        if trait_name not in TRAIT_SOURCE_DEFINITIONS:
            where_parts.append("0 = 1")
            continue
        trait_expression = f"CAST(json_extract(traits_json, '$.{trait_name}') AS REAL)"
        minimum = bounds.get("gte")
        maximum = bounds.get("lte")
        if minimum not in (None, ""):
            where_parts.append(f"{trait_expression} >= ?")
            params.append(float(minimum))
        if maximum not in (None, ""):
            where_parts.append(f"{trait_expression} <= ?")
            params.append(float(maximum))


def build_no_match_suggestions(
    steps: list[dict[str, Any]],
    filters: dict[str, Any],
) -> list[str]:
    suggestions = []
    for index, step in enumerate(steps[1:], start=1):
        previous = steps[index - 1]
        if previous["count"] > 0 and step["count"] == 0:
            label = step["label"]
            if label == "age_group":
                suggestions.append("年龄段可能过窄或不在当前 agent 池里，试试 18-24、25-34、35-44、45-59。")
            elif label in {"province", "city", "county"}:
                suggestions.append(f"{label} 可能没有对应数据，先清空它或只填省份做一次宽查询。")
            elif label == "region_level":
                suggestions.append("Region level 可能和城乡条件冲突，先设为 Any。")
            elif label == "urban_rural":
                suggestions.append("城乡条件可能和层级冲突：区县层通常是 total，城市层才常有 urban/rural。")
            elif label == "min_weight":
                suggestions.append("Min weight 可能太高，先留空。")
            elif label.startswith("trait:"):
                suggestions.append("Trait 区间可能过窄，放宽最小值/最大值或清空该 trait。")
            else:
                suggestions.append(f"{label} 这个条件把结果筛成 0，先清空它再试。")
            break

    if filters.get("region_level") == "county" and filters.get("urban_rural") in {"urban", "rural"}:
        suggestions.append("你选了 county + urban/rural；当前区县 agents 多数是 total，建议 Region level 设 Any 或 Urban/rural 设 Any/total。")
    if not suggestions:
        suggestions.append("逐步放宽条件：先只填 Province，再逐个加入年龄、性别、城乡、收入和 traits。")
    return suggestions


def traits_match(traits: dict[str, float], trait_filters: dict[str, Any]) -> bool:
    for trait_name, bounds in trait_filters.items():
        if not isinstance(bounds, dict):
            continue
        value = traits.get(trait_name)
        if value is None:
            return False
        minimum = bounds.get("gte")
        maximum = bounds.get("lte")
        if minimum not in (None, "") and value < float(minimum):
            return False
        if maximum not in (None, "") and value > float(maximum):
            return False
    return True


def calculate_average_traits(rows: list[sqlite3.Row], total_weight: float) -> dict[str, float]:
    if not rows or total_weight <= 0:
        return {}
    totals: dict[str, float] = {}
    for row in rows:
        traits = json.loads(row["traits_json"])
        for trait_name, value in traits.items():
            totals[trait_name] = totals.get(trait_name, 0.0) + value * row["weight"]
    return {
        trait_name: round(weighted_total / total_weight, 3)
        for trait_name, weighted_total in sorted(totals.items())
    }


def calculate_confidence_summary(
    rows: list[sqlite3.Row],
    total_weight: float,
) -> dict[str, Any]:
    if not rows or total_weight <= 0:
        return {"overall": 0.0, "by_trait": {}}
    overall = sum(row["confidence"] * row["weight"] for row in rows) / total_weight
    trait_totals: dict[str, float] = {}
    for row in rows:
        raw = row["trait_confidence_json"] or "{}"
        trait_confidence = json.loads(raw)
        for trait_name, confidence in trait_confidence.items():
            trait_totals[trait_name] = (
                trait_totals.get(trait_name, 0.0) + confidence * row["weight"]
            )
    return {
        "overall": round(overall, 3),
        "by_trait": {
            trait_name: round(weighted_total / total_weight, 3)
            for trait_name, weighted_total in sorted(trait_totals.items())
        },
        "note": "Confidence is low-to-medium because traits are rule-estimated proxies, not direct survey measurements.",
    }


def summarize_region_adjustments(
    rows: list[sqlite3.Row],
    adjustment_items: list[dict[str, Any]],
    limit: int = 8,
) -> list[dict[str, Any]]:
    provinces = []
    seen = set()
    for row in rows:
        province = row["province"]
        if province and province not in seen:
            seen.add(province)
            provinces.append(province)
        if len(provinces) >= limit:
            break
    available = {
        item["region_name"]: item
        for item in adjustment_items
    }
    return [
        available.get(
            province,
            {
                "region_name": province,
                "adjustment": REGION_ADJUSTMENT_DEFAULT,
                "source_type": "default",
                "confidence": 0.25,
                "note": "No custom regional adjustment; using neutral defaults.",
            },
        )
        for province in provinces
    ]


def summarize_city_tier_adjustments(
    rows: list[sqlite3.Row],
    adjustment_items: list[dict[str, Any]],
    limit: int = 8,
) -> list[dict[str, Any]]:
    cities = []
    seen = set()
    for row in rows:
        city = row["city"]
        if city and city not in seen:
            seen.add(city)
            cities.append(city)
        if len(cities) >= limit:
            break
    available = {
        item["city_name"]: item
        for item in adjustment_items
    }
    return [
        available.get(
            city,
            {
                "city_name": city,
                "city_tier": "standard_city",
                "adjustment": CITY_TIER_ADJUSTMENTS["standard_city"],
                "source_type": "default",
                "confidence": 0.25,
                "note": "No custom city-tier adjustment; using standard city defaults.",
            },
        )
        for city in cities
    ]


def weighted_distribution(
    rows: list[sqlite3.Row],
    field: str,
    total_weight: float,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if not rows or total_weight <= 0:
        return []
    buckets: dict[str, float] = {}
    for row in rows:
        value = row[field] or "unknown"
        buckets[value] = buckets.get(value, 0.0) + row["weight"]
    items = sorted(buckets.items(), key=lambda item: item[1], reverse=True)
    if limit:
        items = items[:limit]
    return [
        {
            "value": value,
            "weight": round(weight, 3),
            "share": round(weight / total_weight, 4),
        }
        for value, weight in items
    ]


def calculate_top_tags(rows: list[sqlite3.Row], limit: int = 12) -> list[dict[str, Any]]:
    tag_weights: dict[str, float] = {}
    for row in rows:
        tags = json.loads(row["tags_json"])
        for tag in tags:
            tag_weights[tag] = tag_weights.get(tag, 0.0) + row["weight"]
    top_items = sorted(tag_weights.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [{"tag": tag, "weight": round(weight, 3)} for tag, weight in top_items]


def serialize_agent(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "agent_id": row["agent_id"],
        "cell_id": row["cell_id"],
        "country": row["country"],
        "region_level": row["region_level"],
        "province": row["province"],
        "city": row["city"],
        "county": row["county"],
        "year": row["year"],
        "age_group": row["age_group"],
        "gender": row["gender"],
        "urban_rural": row["urban_rural"],
        "education_level": row["education_level"],
        "income_band": row["income_band"],
        "weight": row["weight"],
        "traits": json.loads(row["traits_json"]),
        "trait_confidence": json.loads(row["trait_confidence_json"] or "{}"),
        "confidence": row["confidence"],
        "tags": json.loads(row["tags_json"]),
        "sources": json.loads(row["sources_json"]),
        "lineage": json.loads(row["lineage_json"] or "{}"),
        "trait_calibration_version_id": row["trait_calibration_version_id"],
        "trait_joint_model_version_id": row["trait_joint_model_version_id"],
        "population_base_version_id": row["population_base_version_id"],
        "version": row["version"],
    }


def sampling_agent_view(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "agent_id": row["agent_id"],
        "province": row["province"],
        "city": row["city"],
        "county": row["county"],
        "age_group": row["age_group"],
        "gender": row["gender"],
        "urban_rural": row["urban_rural"],
        "income_band": row["income_band"],
        "weight": row["weight"],
        "traits": json.loads(row["traits_json"]),
    }


def trait_sampling_band(agent: dict[str, Any], trait_name: str) -> str:
    value = float(agent.get("traits", {}).get(trait_name, 0.5))
    standard = TRAIT_FILTER_STANDARDS[trait_name]
    if value <= float(standard["p25"]):
        return "low"
    if value >= float(standard["p75"]):
        return "high"
    return "middle"


def sampling_geography(agent: dict[str, Any], filters: dict[str, Any]) -> str:
    if filters.get("city"):
        return str(agent.get("county") or agent.get("city") or agent.get("province") or "unknown")
    if filters.get("province"):
        return str(agent.get("city") or agent.get("province") or "unknown")
    return str(agent.get("province") or "unknown")


def sampling_stratum(agent: dict[str, Any], filters: dict[str, Any]) -> tuple[str, ...]:
    return (
        sampling_geography(agent, filters),
        str(agent.get("age_group") or "unknown"),
        str(agent.get("gender") or "unknown"),
        str(agent.get("urban_rural") or "unknown"),
        str(agent.get("income_band") or "unknown"),
        trait_sampling_band(agent, "privacy_concern"),
        trait_sampling_band(agent, "innovation_adoption"),
        trait_sampling_band(agent, "price_sensitivity"),
    )


def deterministic_weighted_key(weight: float, *parts: Any) -> float:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()
    unit_value = (int.from_bytes(digest[:8], "big") + 1) / ((1 << 64) + 1)
    return -math.log(unit_value) / max(float(weight), 1e-9)


def weighted_stratified_sample(
    agents: list[dict[str, Any]],
    sample_size: int,
    seed: str,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not agents or sample_size <= 0:
        return []
    filters = filters or {}
    sample_size = min(int(sample_size), len(agents))
    strata: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for agent in agents:
        strata.setdefault(sampling_stratum(agent, filters), []).append(agent)

    ranked_strata = sorted(
        strata.items(),
        key=lambda item: deterministic_weighted_key(
            sum(max(float(agent.get("weight", 0.0)), 0.0) for agent in item[1]),
            seed,
            "stratum",
            *item[0],
        ),
    )
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for stratum, members in ranked_strata[:sample_size]:
        member = min(
            members,
            key=lambda agent: deterministic_weighted_key(
                float(agent.get("weight", 0.0)),
                seed,
                "member",
                *stratum,
                agent.get("agent_id"),
            ),
        )
        selected.append(member)
        selected_ids.add(str(member.get("agent_id")))

    if len(selected) < sample_size:
        remaining = [
            agent for agent in agents if str(agent.get("agent_id")) not in selected_ids
        ]
        remaining.sort(
            key=lambda agent: deterministic_weighted_key(
                float(agent.get("weight", 0.0)), seed, "remainder", agent.get("agent_id")
            )
        )
        selected.extend(remaining[: sample_size - len(selected)])
    return selected


def summarize_sampling_pool(
    agents: list[dict[str, Any]], filters: dict[str, Any]
) -> dict[str, Any]:
    return {
        "method": "weighted_stratified_without_replacement_v1",
        "candidate_pool_size": len(agents),
        "strata_available": len({sampling_stratum(agent, filters) for agent in agents}),
        "dimensions": [
            "geography",
            "age_group",
            "gender",
            "urban_rural",
            "income_band",
            "privacy_concern_band",
            "innovation_adoption_band",
            "price_sensitivity_band",
        ],
        "candidate_limit": SAMPLING_CANDIDATE_LIMIT,
    }


def compact_filters(filters: dict[str, Any]) -> dict[str, Any]:
    compacted = {}
    for key, value in filters.items():
        if value in (None, "", [], {}):
            continue
        compacted[key] = value
    return compacted


def save_cohort(
    connection: sqlite3.Connection,
    name: str,
    description: str,
    filters: dict[str, Any],
    result: dict[str, Any],
    add_to_comparison: bool = False,
    *,
    commit: bool = True,
) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat()
    cohort_id = stable_id("cohort", name, json.dumps(filters, sort_keys=True), created_at)
    record = {
        "cohort_id": cohort_id,
        "name": name,
        "description": description,
        "filters_json": json.dumps(compact_filters(filters), ensure_ascii=False),
        "result_json": json.dumps(result, ensure_ascii=False),
        "matched_agents": result["matched_agents"],
        "total_weight": result["total_weight"],
        "in_comparison_pool": int(add_to_comparison),
        "comparison_added_at": created_at if add_to_comparison else None,
        "created_at": created_at,
    }
    connection.execute(
        """
        INSERT INTO cohorts (
            cohort_id, name, description, filters_json, result_json,
            matched_agents, total_weight, in_comparison_pool,
            comparison_added_at, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["cohort_id"],
            record["name"],
            record["description"],
            record["filters_json"],
            record["result_json"],
            record["matched_agents"],
            record["total_weight"],
            record["in_comparison_pool"],
            record["comparison_added_at"],
            record["created_at"],
        ),
    )
    if commit:
        connection.commit()
    return serialize_cohort_record(record)


def list_cohorts(
    connection: sqlite3.Connection,
    limit: int = 25,
    search: str | None = None,
) -> list[dict[str, Any]]:
    query = " ".join(str(search or "").split())
    if query:
        pattern = f"%{query}%"
        rows = connection.execute(
            """
            SELECT *
            FROM cohorts
            WHERE name LIKE ? OR description LIKE ? OR cohort_id LIKE ? OR filters_json LIKE ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (pattern, pattern, pattern, pattern, limit),
        ).fetchall()
    else:
        rows = connection.execute(
            """
            SELECT *
            FROM cohorts
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [serialize_cohort_row(row, include_result=False) for row in rows]


def list_comparison_cohorts(
    connection: sqlite3.Connection, limit: int = 100
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT *
        FROM cohorts
        WHERE in_comparison_pool = 1
        ORDER BY comparison_added_at DESC, created_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [serialize_cohort_row(row, include_result=False) for row in rows]


def add_cohort_to_comparison(
    connection: sqlite3.Connection, cohort_id: str
) -> bool:
    row = connection.execute(
        "SELECT in_comparison_pool FROM cohorts WHERE cohort_id = ?",
        (cohort_id,),
    ).fetchone()
    if row is None:
        return False
    if not bool(row["in_comparison_pool"]):
        connection.execute(
            """
            UPDATE cohorts
            SET in_comparison_pool = 1, comparison_added_at = ?
            WHERE cohort_id = ?
            """,
            (datetime.now(timezone.utc).isoformat(), cohort_id),
        )
        connection.commit()
    return True


def remove_cohort_from_comparison(
    connection: sqlite3.Connection, cohort_id: str
) -> bool:
    cursor = connection.execute(
        """
        UPDATE cohorts
        SET in_comparison_pool = 0, comparison_added_at = NULL
        WHERE cohort_id = ? AND in_comparison_pool = 1
        """,
        (cohort_id,),
    )
    connection.commit()
    return cursor.rowcount > 0


def get_cohort(
    connection: sqlite3.Connection, cohort_id: str, *, refresh: bool = True
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM cohorts WHERE cohort_id = ?",
        (cohort_id,),
    ).fetchone()
    if row is None:
        return None
    cohort = serialize_cohort_row(row, include_result=True)
    if not refresh:
        return cohort
    active_calibration = get_active_trait_calibration(connection)
    active_version_id = active_calibration.get("trait_calibration_version_id")
    result_version_id = (
        cohort.get("result", {})
        .get("trait_calibration", {})
        .get("trait_calibration_version_id")
    )
    active_population_base = get_active_population_base(connection)
    active_population_version_id = active_population_base.get(
        "population_base_version_id"
    )
    result_population_version_id = (
        cohort.get("result", {})
        .get("population_basis", {})
        .get("population_base_version_id")
    )
    trait_is_stale = active_version_id and result_version_id != active_version_id
    active_joint_model = get_active_joint_trait_model(connection)
    active_joint_version_id = active_joint_model.get(
        "trait_joint_model_version_id"
    )
    result_joint_version_id = (
        cohort.get("result", {})
        .get("joint_trait_model", {})
        .get("trait_joint_model_version_id")
    )
    joint_trait_is_stale = (
        active_joint_version_id
        and result_joint_version_id != active_joint_version_id
    )
    population_is_stale = (
        active_population_version_id
        and result_population_version_id != active_population_version_id
    )
    if trait_is_stale or joint_trait_is_stale or population_is_stale:
        filters = dict(cohort.get("filters", {}))
        filters["limit"] = min(max(int(filters.get("limit") or 20), 1), 100)
        refreshed_result = query_cohort(connection, filters)
        cohort["result"] = refreshed_result
        cohort["matched_agents"] = refreshed_result["matched_agents"]
        cohort["total_weight"] = refreshed_result["total_weight"]
        connection.execute(
            """
            UPDATE cohorts
            SET result_json = ?, matched_agents = ?, total_weight = ?
            WHERE cohort_id = ?
            """,
            (
                json.dumps(refreshed_result, ensure_ascii=False),
                refreshed_result["matched_agents"],
                refreshed_result["total_weight"],
                cohort_id,
            ),
        )
        connection.commit()
    return cohort


def ensure_cohort_sampling_pool(
    connection: sqlite3.Connection, cohort: dict[str, Any]
) -> dict[str, Any]:
    if cohort.get("result", {}).get("sampling_candidates"):
        return cohort
    filters = dict(cohort.get("filters", {}))
    filters["limit"] = min(max(int(filters.get("limit") or 20), 1), 100)
    refreshed_result = query_cohort(connection, filters)
    cohort["result"] = refreshed_result
    cohort["matched_agents"] = refreshed_result["matched_agents"]
    cohort["total_weight"] = refreshed_result["total_weight"]
    connection.execute(
        """
        UPDATE cohorts
        SET result_json = ?, matched_agents = ?, total_weight = ?
        WHERE cohort_id = ?
        """,
        (
            json.dumps(refreshed_result, ensure_ascii=False),
            refreshed_result["matched_agents"],
            refreshed_result["total_weight"],
            cohort["cohort_id"],
        ),
    )
    connection.commit()
    return cohort


def serialize_cohort_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "cohort_id": record["cohort_id"],
        "name": record["name"],
        "description": record["description"],
        "filters": json.loads(record["filters_json"]),
        "matched_agents": record["matched_agents"],
        "total_weight": record["total_weight"],
        "in_comparison_pool": bool(record.get("in_comparison_pool", 0)),
        "comparison_added_at": record.get("comparison_added_at"),
        "created_at": record["created_at"],
        "result": json.loads(record["result_json"]),
    }


def serialize_cohort_row(row: sqlite3.Row, include_result: bool) -> dict[str, Any]:
    record = {
        "cohort_id": row["cohort_id"],
        "name": row["name"],
        "description": row["description"],
        "filters": json.loads(row["filters_json"]),
        "matched_agents": row["matched_agents"],
        "total_weight": row["total_weight"],
        "in_comparison_pool": bool(row["in_comparison_pool"]),
        "comparison_added_at": row["comparison_added_at"],
        "created_at": row["created_at"],
    }
    if include_result:
        record["result"] = json.loads(row["result_json"])
    return record


def build_factor_graph(
    simulation_id: str,
    cohort: dict[str, Any],
    traits: dict[str, float],
    scenario_profile: dict[str, Any],
    score: dict[str, Any],
    baseline_profile: dict[str, Any],
    calibration: dict[str, Any],
    model_version: str,
    created_at: str,
) -> dict[str, Any]:
    cohort_result = cohort.get("result", {})
    confidence = cohort_result.get("confidence_summary", {}).get("overall")
    graph_id = stable_id("graph", simulation_id, model_version)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def add_node(
        node_id: str,
        node_type: str,
        label: str,
        value: Any,
        node_confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        nodes.append(
            {
                "node_id": node_id,
                "node_type": node_type,
                "label": label,
                "value": value,
                "confidence": node_confidence,
                "metadata": metadata or {},
            }
        )

    def add_edge(
        source: str,
        target: str,
        relation: str,
        weight: float,
        contribution: float,
        explanation: str,
    ) -> None:
        rounded_contribution = round(contribution, 4)
        polarity = "positive" if rounded_contribution > 0 else "negative" if rounded_contribution < 0 else "neutral"
        edges.append(
            {
                "edge_id": stable_id("edge", graph_id, source, target, relation),
                "source_node_id": source,
                "target_node_id": target,
                "relation": relation,
                "weight": round(weight, 4),
                "contribution": rounded_contribution,
                "polarity": polarity,
                "explanation": explanation,
            }
        )

    outcome_id = "outcome:adoption_probability"
    add_node(
        "baseline:dynamic",
        "baseline",
        "动态基础接受度",
        baseline_profile.get("value", 0.0),
        baseline_profile.get("confidence"),
        {
            "version": baseline_profile.get("version"),
            "baseline_model_id": baseline_profile.get("baseline_model_id"),
            "baseline_model_version": baseline_profile.get(
                "baseline_model_version"
            ),
            "product_category": baseline_profile.get("product_category"),
            "validation_status": baseline_profile.get("validation_status"),
            "observed_trials": baseline_profile.get("observed_trials"),
        },
    )
    add_node(
        outcome_id,
        "outcome",
        "预测接受概率",
        score.get("adoption_probability", 0.0),
        confidence,
        {"risk_flags": score.get("risk_flags", [])},
    )
    baseline_labels = {
        "global_prior": "全局先验",
        "product_category": "产品类别调节",
        "target_population": "目标人群调节",
        "historical_feedback": "历史反馈调节",
    }
    for component in baseline_profile.get("components", []):
        component_key = component.get("component", "unknown")
        node_id = f"baseline_component:{component_key}"
        add_node(
            node_id,
            "baseline_component",
            baseline_labels.get(component_key, component_key),
            component,
            component.get("confidence"),
        )
        add_edge(
            node_id,
            outcome_id,
            "baseline_component",
            1.0,
            float(component.get("adjustment", 0.0)),
            f"动态 baseline 来源：{component.get('source')}。{component.get('note', '')}",
        )

    promotion_strength = max(
        float(scenario_profile.get("trial_strength", 0.0) or 0.0),
        float(scenario_profile.get("promotion_strength", 0.0) or 0.0),
    )
    financial_active = bool(scenario_profile.get("financial_context_active"))
    financial_market_risk = float(scenario_profile.get("financial_market_risk", 0.0) or 0.0) if financial_active else 0.0
    liquidity_constraint = float(scenario_profile.get("liquidity_constraint", 0.0) or 0.0) if financial_active else 0.0
    leverage_intensity = float(scenario_profile.get("leverage_intensity", 0.0) or 0.0) if financial_active else 0.0
    financial_assurance = float(scenario_profile.get("financial_assurance", 0.0) or 0.0) if financial_active else 0.0
    financial_assurance_contribution = 0.08 * financial_assurance * (
        0.5 * traits.get("risk_aversion", 0.5) + 0.5 * traits.get("trust_need", 0.5)
    )
    competition_pressure = float(scenario_profile.get("market_competition_pressure", 0.0) or 0.0)
    economic_pressure = float(scenario_profile.get("economic_pressure", 0.0) or 0.0)
    economic_tailwind = float(scenario_profile.get("economic_tailwind", 0.0) or 0.0)
    market_data_active = bool(scenario_profile.get("market_data_active"))
    macro_demand_signal = float(scenario_profile.get("macro_demand_signal", 0.5) or 0.5)
    inflation_pressure = float(scenario_profile.get("inflation_pressure", 0.0) or 0.0)
    labor_market_pressure = float(scenario_profile.get("labor_market_pressure", 0.0) or 0.0)
    factor_specs = [
        ("trait:innovation_adoption", "latent_trait", "创新接受度", traits.get("innovation_adoption", 0.5), 0.28, 0.28 * traits.get("innovation_adoption", 0.5), "创新接受度直接提高接受概率。"),
        ("interaction:social_spread", "interaction", "社会传播匹配", {"social_influence": traits.get("social_influence", 0.5), "social_spread": scenario_profile.get("social_spread", 0.0)}, 0.12, 0.12 * traits.get("social_influence", 0.5) * scenario_profile.get("social_spread", 0.0), "社会影响力与传播型场景共同推动接受。"),
        ("scenario:innovation_fit", "scenario", "创新场景匹配", scenario_profile.get("innovation_fit", 0.0), 0.18, 0.18 * scenario_profile.get("innovation_fit", 0.0), "场景中的创新价值提高接受概率。"),
        ("interaction:promotion_incentive", "interaction", "促销降低首期门槛", {"promotion_types": scenario_profile.get("promotion_types", []), "promotion_strength": promotion_strength, "introductory_price": scenario_profile.get("introductory_price_amount"), "regular_monthly_price": scenario_profile.get("regular_monthly_price"), "price_sensitivity": traits.get("price_sensitivity", 0.5)}, 0.10, 0.10 * promotion_strength * (0.5 + 0.5 * traits.get("price_sensitivity", 0.5)), "免费试用、首期折扣、优惠券或退款保障降低首次决策门槛，但长期价格仍单独计分。"),
        ("interaction:price_pressure", "interaction", "价格阻力", {"price_sensitivity": traits.get("price_sensitivity", 0.5), "price_intensity": scenario_profile.get("price_intensity", 0.0), "price_amount": scenario_profile.get("price_amount")}, -0.18, -0.18 * traits.get("price_sensitivity", 0.5) * scenario_profile.get("price_intensity", 0.0), "价格敏感度与价格强度共同降低接受概率。"),
        ("interaction:privacy_pressure", "interaction", "隐私阻力", {"privacy_concern": traits.get("privacy_concern", 0.5), "privacy_intensity": scenario_profile.get("privacy_intensity", 0.0)}, -0.20, -0.20 * traits.get("privacy_concern", 0.5) * scenario_profile.get("privacy_intensity", 0.0), "隐私担忧与数据要求共同降低接受概率。"),
        ("trait:risk_aversion", "latent_trait", "风险规避", traits.get("risk_aversion", 0.5), -0.12, -0.12 * traits.get("risk_aversion", 0.5), "风险规避形成基础阻力。"),
        ("interaction:trust_pressure", "interaction", "信任门槛", {"trust_need": traits.get("trust_need", 0.5), "trust_requirement": scenario_profile.get("trust_requirement", 0.0)}, -0.10, -0.10 * traits.get("trust_need", 0.5) * scenario_profile.get("trust_requirement", 0.0), "信任需求与高信任场景共同降低接受概率。"),
        ("interaction:financial_market_risk", "interaction", "金融市场风险", {"risk_aversion": traits.get("risk_aversion", 0.5), "financial_market_risk": financial_market_risk, "market_cycle": scenario_profile.get("market_cycle")}, -0.12, -0.12 * traits.get("risk_aversion", 0.5) * financial_market_risk, "明确写出的市场风险与风险规避共同降低金融产品接受概率。"),
        ("interaction:liquidity_constraint", "interaction", "流动性约束", {"risk_aversion": traits.get("risk_aversion", 0.5), "liquidity_constraint": liquidity_constraint}, -0.08, -0.08 * traits.get("risk_aversion", 0.5) * liquidity_constraint, "锁定期、封闭期或赎回限制会降低资金灵活性。"),
        ("interaction:leverage_risk", "interaction", "杠杆风险", {"risk_aversion": traits.get("risk_aversion", 0.5), "leverage_intensity": leverage_intensity}, -0.07, -0.07 * traits.get("risk_aversion", 0.5) * leverage_intensity, "杠杆放大损失可能性，对风险规避人群形成额外阻力。"),
        ("interaction:financial_assurance", "interaction", "金融合规与保障", {"risk_aversion": traits.get("risk_aversion", 0.5), "trust_need": traits.get("trust_need", 0.5), "financial_assurance": financial_assurance, "principal_protection": scenario_profile.get("principal_protection")}, 0.08, financial_assurance_contribution, "持牌、监管、托管或本金保障降低金融场景的信任与风险门槛。"),
        ("scenario:market_competition", "scenario", "市场竞争压力", {"competition_intensity": scenario_profile.get("market_competition_intensity", "unknown"), "pressure": competition_pressure}, -0.035, -0.035 * competition_pressure, "竞争越强，获客、注意力与差异化压力越大。"),
        ("interaction:economic_pressure", "interaction", "经济需求压力", {"economic_outlook": scenario_profile.get("economic_outlook", "unknown"), "price_sensitivity": traits.get("price_sensitivity", 0.5), "pressure": economic_pressure}, -0.055, -0.055 * economic_pressure * traits.get("price_sensitivity", 0.5), "经济放缓或衰退会放大价格敏感人群的需求压力。"),
        ("interaction:economic_tailwind", "interaction", "经济扩张助力", {"economic_outlook": scenario_profile.get("economic_outlook", "unknown"), "innovation_adoption": traits.get("innovation_adoption", 0.5)}, 0.025, 0.025 * economic_tailwind * traits.get("innovation_adoption", 0.5), "经济扩张对创新产品尝试形成有限正向条件。"),
        ("market:macro_demand", "market_snapshot", "真实宏观需求信号", {"active": market_data_active, "signal": macro_demand_signal, "context_id": scenario_profile.get("market_context_id")}, 0.08, 0.08 * (macro_demand_signal - 0.5) if market_data_active else 0.0, "冻结市场快照形成有界宏观需求调节；它不是产品采用率。"),
        ("market:inflation_pressure", "market_snapshot", "真实通胀压力", {"active": market_data_active, "pressure": inflation_pressure, "price_sensitivity": traits.get("price_sensitivity", 0.5)}, -0.045, -0.045 * inflation_pressure * traits.get("price_sensitivity", 0.5) if market_data_active else 0.0, "公开通胀快照与价格敏感度共同形成有限价格压力。"),
        ("market:labor_pressure", "market_snapshot", "真实就业压力", {"active": market_data_active, "pressure": labor_market_pressure, "price_sensitivity": traits.get("price_sensitivity", 0.5)}, -0.035, -0.035 * labor_market_pressure * traits.get("price_sensitivity", 0.5) if market_data_active else 0.0, "公开就业快照提供宏观需求背景，不直接代表产品转化。"),
    ]
    for node_id, node_type, label, value, weight, contribution, explanation in factor_specs:
        add_node(node_id, node_type, label, value, confidence)
        add_edge(node_id, outcome_id, "influences", weight, contribution, explanation)

    for index, item in enumerate(cohort_result.get("region_adjustments", [])[:8]):
        node_id = f"region:{index}"
        add_node(node_id, "region_adjustment", item.get("region_name") or "地区调节", item.get("adjustment", {}), item.get("confidence"))
        add_edge(node_id, "trait:innovation_adoption", "adjusts_traits", 1.0, 0.0, "地区规则已在人群平均 traits 中生效，避免重复计分。")
    for index, item in enumerate(cohort_result.get("city_tier_adjustments", [])[:8]):
        node_id = f"city_tier:{index}"
        add_node(node_id, "city_adjustment", f"{item.get('city_name')} / {item.get('city_tier')}", item.get("adjustment", {}), item.get("confidence"))
        add_edge(node_id, "trait:innovation_adoption", "adjusts_traits", 1.0, 0.0, "城市等级规则已在人群平均 traits 中生效，避免重复计分。")

    if calibration.get("is_applied"):
        add_node(
            "feedback:calibration",
            "feedback",
            "真实反馈校准",
            calibration.get("model", {}).get("calibration_version_id"),
            calibration.get("model", {}).get("confidence"),
            {"feedback_count": calibration.get("model", {}).get("feedback_count", 0)},
        )
        add_edge("feedback:calibration", "baseline:dynamic", "calibrates_baseline", 1.0, 0.0, "历史反馈偏置已进入动态 baseline，证据边不重复计分。")

    ranked_edges = sorted(
        (edge for edge in edges if edge["target_node_id"] == outcome_id),
        key=lambda edge: abs(edge["contribution"]),
        reverse=True,
    )
    return {
        "graph_id": graph_id,
        "simulation_id": simulation_id,
        "cohort_id": cohort["cohort_id"],
        "model_version": model_version,
        "created_at": created_at,
        "nodes": nodes,
        "edges": edges,
        "top_contributors": ranked_edges[:6],
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "positive_contribution": round(sum(max(edge["contribution"], 0.0) for edge in ranked_edges), 4),
            "negative_contribution": round(sum(min(edge["contribution"], 0.0) for edge in ranked_edges), 4),
        },
    }


def save_factor_graph(connection: sqlite3.Connection, graph: dict[str, Any]) -> None:
    connection.execute(
        "INSERT INTO factor_graph_snapshots (graph_id, simulation_id, cohort_id, model_version, graph_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (graph["graph_id"], graph["simulation_id"], graph["cohort_id"], graph["model_version"], json.dumps(graph, ensure_ascii=False), graph["created_at"]),
    )
    connection.executemany(
        "INSERT INTO factor_graph_nodes (graph_id, node_id, node_type, label, value_json, confidence, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (graph["graph_id"], node["node_id"], node["node_type"], node["label"], json.dumps(node["value"], ensure_ascii=False), node.get("confidence"), json.dumps(node.get("metadata", {}), ensure_ascii=False))
            for node in graph["nodes"]
        ],
    )
    connection.executemany(
        "INSERT INTO factor_graph_edges (graph_id, edge_id, source_node_id, target_node_id, relation, weight, contribution, polarity, explanation) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (graph["graph_id"], edge["edge_id"], edge["source_node_id"], edge["target_node_id"], edge["relation"], edge["weight"], edge["contribution"], edge["polarity"], edge["explanation"])
            for edge in graph["edges"]
        ],
    )


def get_factor_graph(connection: sqlite3.Connection, simulation_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT graph_json FROM factor_graph_snapshots WHERE simulation_id = ?",
        (simulation_id,),
    ).fetchone()
    return json.loads(row["graph_json"]) if row else None


def get_simulation(connection: sqlite3.Connection, simulation_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM simulation_runs WHERE simulation_id = ?",
        (simulation_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "simulation_id": row["simulation_id"],
        "cohort_id": row["cohort_id"],
        "scenario": row["scenario"],
        "model_version": row["model_version"],
        "created_at": row["created_at"],
        **json.loads(row["result_json"]),
    }


def select_representative_agents(
    cohort: dict[str, Any],
    sample_size: int,
    seed: str = "representative-agent-sample-v1",
) -> list[dict[str, Any]]:
    cohort_result = cohort.get("result", {})
    parents = list(
        cohort_result.get("sampling_candidates")
        or cohort_result.get("sample_agents", [])
    )
    filters = cohort.get("filters", {})
    sample_size = min(max(int(sample_size), 1), 12)
    selected_parents = weighted_stratified_sample(
        parents,
        min(sample_size, len(parents)),
        seed=seed,
        filters=filters,
    )
    selected: list[dict[str, Any]] = []
    seen_personas: set[str] = set()
    persona_offset = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16) % len(
        BEHAVIORAL_PERSONAS
    )
    for pass_index in range(len(BEHAVIORAL_PERSONAS)):
        for parent_index, parent in enumerate(selected_parents):
            persona = BEHAVIORAL_PERSONAS[
                (parent_index + pass_index + persona_offset) % len(BEHAVIORAL_PERSONAS)
            ]
            persona_id = stable_id("persona", parent["agent_id"], persona["key"])
            if persona_id in seen_personas:
                continue
            seen_personas.add(persona_id)
            selected.append(
                {
                    **parent,
                    "agent_id": persona_id,
                    "source_agent_id": parent["agent_id"],
                    "behavioral_variant": persona["key"],
                    "behavioral_variant_label": persona["label"],
                    "weight": round(
                        float(parent.get("weight", 0.0)) * persona["weight_share"], 3
                    ),
                    "traits": apply_numeric_deltas(
                        parent.get("traits", {}), persona["trait_deltas"]
                    ),
                    "persona_weight_share": persona["weight_share"],
                    "sampling_stratum": " / ".join(sampling_stratum(parent, filters)),
                }
            )
            if len(selected) >= sample_size:
                return selected
    return selected


def build_agent_simulation_inputs(
    cohort: dict[str, Any],
    simulation: dict[str, Any],
    sample_size: int,
    sample_seed: str = "representative-agent-sample-v1",
    *,
    selected_agents: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    agents = (select_representative_agents(cohort, sample_size, seed=sample_seed)
              if selected_agents is None else selected_agents)
    scenario_profile = simulation.get("scenario_profile", {})
    calibration = simulation.get("calibration", {})
    baseline_value = float(
        simulation.get("baseline_profile", {}).get("value", GLOBAL_BASELINE_PRIOR["value"])
    )
    trait_deltas = calibration.get("trait_deltas", {}) if calibration.get("is_applied") else {}
    inputs = []
    for agent in agents:
        traits = apply_numeric_deltas(agent.get("traits", {}), trait_deltas)
        score = calculate_scenario_score(traits, scenario_profile, baseline_value)
        inputs.append(
            {
                "agent_id": agent["agent_id"],
                "source_agent_id": agent.get("source_agent_id", agent["agent_id"]),
                "behavioral_variant": agent.get("behavioral_variant"),
                "behavioral_variant_label": agent.get("behavioral_variant_label"),
                "persona_weight_share": agent.get("persona_weight_share", 1.0),
                "represented_weight": float(agent.get("weight", 0.0)),
                "sampling_stratum": agent.get("sampling_stratum"),
                "demographics": {
                    "province": agent.get("province"),
                    "city": agent.get("city"),
                    "county": agent.get("county"),
                    "age_group": agent.get("age_group"),
                    "gender": agent.get("gender"),
                    "urban_rural": agent.get("urban_rural"),
                    "education_level": agent.get("education_level"),
                    "income_band": agent.get("income_band"),
                },
                "traits": traits,
                "data_confidence": float(agent.get("confidence", 0.0)),
                "tags": agent.get("tags", []),
                "dynamic_baseline_probability": round(baseline_value, 4),
                "deterministic_probability": score["adoption_probability"],
            }
        )
    return inputs


def build_agent_journey_inputs(
    cohort: dict[str, Any],
    simulation: dict[str, Any],
    sample_size: int,
    sample_seed: str = "representative-agent-journey-sample-v1",
    *,
    selected_agents: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    inputs = build_agent_simulation_inputs(
        cohort,
        simulation,
        sample_size,
        sample_seed=sample_seed,
        selected_agents=selected_agents,
    )
    scenario_profile = simulation.get("scenario_profile", {})
    baseline_profile = simulation.get("baseline_profile", {})
    confidence_summary = simulation.get("confidence_summary", {})
    target_stage = (
        simulation.get("behavior_journey", {}).get("target_stage")
        or scenario_profile.get("target_behavior_stage")
    )
    for item in inputs:
        item["rule_journey"] = calculate_rule_journey(
            item.get("traits", {}),
            scenario_profile,
            baseline_profile,
            float(item.get("represented_weight", 0.0)),
            confidence_summary,
            target_stage=target_stage,
        )
    return inputs


def calculate_sampling_convergence(
    cohort: dict[str, Any],
    simulation: dict[str, Any],
    sample_size: int,
    repeats: int = SAMPLING_CONVERGENCE_REPEATS,
) -> dict[str, Any]:
    repeats = min(max(int(repeats), 5), 100)
    estimates: list[float] = []
    for repeat_index in range(repeats):
        repeat_inputs = build_agent_simulation_inputs(
            cohort,
            simulation,
            sample_size,
            sample_seed=f"{simulation.get('simulation_id', 'simulation')}:{sample_size}:{repeat_index}",
        )
        weight_total = sum(float(item.get("represented_weight", 0.0)) for item in repeat_inputs)
        if weight_total <= 0:
            continue
        estimates.append(
            sum(
                float(item.get("deterministic_probability", 0.0))
                * float(item.get("represented_weight", 0.0))
                for item in repeat_inputs
            )
            / weight_total
        )

    if not estimates:
        return {
            "method": "repeated_weighted_stratified_rule_estimate_v1",
            "repeats": 0,
            "is_converged": False,
            "quality": "insufficient",
            "warning": "没有足够的有效样本计算收敛性。",
        }
    estimate_mean = sum(estimates) / len(estimates)
    variance = (
        sum((value - estimate_mean) ** 2 for value in estimates) / (len(estimates) - 1)
        if len(estimates) > 1
        else 0.0
    )
    standard_deviation = math.sqrt(variance)
    ci_half_width = 1.96 * standard_deviation / math.sqrt(len(estimates))
    ci_width = ci_half_width * 2
    baseline_probability = float(simulation.get("adoption_probability", 0.0))
    baseline_delta = estimate_mean - baseline_probability
    is_converged = (
        ci_width <= SAMPLING_CONVERGENCE_MAX_CI_WIDTH
        and abs(baseline_delta) <= SAMPLING_CONVERGENCE_MAX_CI_WIDTH
    )
    quality = "high" if ci_width <= 0.03 else "moderate" if ci_width <= 0.05 else "low"
    warning = None
    if not is_converged:
        warning = (
            "重复抽样尚未稳定贴近全量规则 baseline；请增大样本或缩小目标人群后复核。"
        )
    return {
        "method": "repeated_weighted_stratified_rule_estimate_v1",
        "repeats": len(estimates),
        "sample_size": sample_size,
        "mean_probability": round(estimate_mean, 4),
        "standard_deviation": round(standard_deviation, 4),
        "minimum_probability": round(min(estimates), 4),
        "maximum_probability": round(max(estimates), 4),
        "confidence_interval_95": [
            round(max(estimate_mean - ci_half_width, 0.0), 4),
            round(min(estimate_mean + ci_half_width, 1.0), 4),
        ],
        "confidence_interval_width": round(ci_width, 4),
        "full_cohort_rule_probability": round(baseline_probability, 4),
        "mean_vs_full_cohort_delta": round(baseline_delta, 4),
        "is_converged": is_converged,
        "quality": quality,
        "warning": warning,
    }


def build_sampling_diagnostics(
    cohort: dict[str, Any],
    simulation: dict[str, Any],
    sample_size: int,
    selected_inputs: list[dict[str, Any]],
) -> dict[str, Any]:
    cohort_result = cohort.get("result", {})
    candidates = cohort_result.get("sampling_candidates") or cohort_result.get(
        "sample_agents", []
    )
    pool_summary = cohort_result.get("sampling_summary") or summarize_sampling_pool(
        candidates, cohort.get("filters", {})
    )
    return {
        **pool_summary,
        "requested_sample_size": sample_size,
        "selected_source_agents": len(
            {item.get("source_agent_id") for item in selected_inputs}
        ),
        "selected_strata": len(
            {item.get("sampling_stratum") for item in selected_inputs if item.get("sampling_stratum")}
        ),
        "convergence": calculate_sampling_convergence(cohort, simulation, sample_size),
    }


VALID_AGENT_DECISIONS = {"adopt", "reject", "uncertain"}
LLM_RESIDUAL_BLEND_VERSION = "quality_gated_baseline_residual_v3"
LLM_LEGACY_BLEND_VERSION = "quality_gated_blend_v2_probability_source"
LLM_STANCE_LEVELS = {
    "strongly_negative": -2.0,
    "negative": -1.0,
    "neutral": 0.0,
    "positive": 1.0,
    "strongly_positive": 2.0,
}
KNOWN_ADOPTION_DRIVERS = {
    "affordable_price",
    "financial_assurance",
    "free_trial",
    "high_innovation_adoption",
    "high_social_influence",
    "low_price_sensitivity",
    "low_privacy_concern",
    "low_risk_aversion",
    "low_trust_need",
    "perceived_value",
    "promotion_incentive",
    "refund_guarantee",
    "strong_product_fit",
}
KNOWN_ADOPTION_BARRIERS = {
    "financial_market_risk",
    "high_price_sensitivity",
    "high_privacy_concern",
    "high_risk_aversion",
    "high_trust_need",
    "leverage_risk",
    "liquidity_constraint",
    "low_innovation_adoption",
    "low_social_influence",
    "privacy_risk",
    "unaffordable_price",
    "weak_product_fit",
    "weak_financial_assurance",
}
TRAIT_DECISION_METADATA = {
    "innovation_adoption": {
        "label": "创新接受度",
        "positive": True,
        "aliases": ("创新采纳", "创新接受", "创新采用"),
    },
    "social_influence": {
        "label": "社会影响",
        "positive": True,
        "aliases": ("社会影响",),
    },
    "price_sensitivity": {
        "label": "价格敏感度",
        "positive": False,
        "aliases": ("价格敏感",),
    },
    "privacy_concern": {
        "label": "隐私担忧",
        "positive": False,
        "aliases": ("隐私关注", "隐私担忧"),
    },
    "risk_aversion": {
        "label": "风险规避",
        "positive": False,
        "aliases": ("风险厌恶", "风险规避"),
    },
    "trust_need": {
        "label": "信任需求",
        "positive": False,
        "aliases": ("信任需求",),
    },
}


def classify_adoption_probability(value: Any) -> str:
    try:
        probability = float(value)
    except (TypeError, ValueError):
        probability = 0.0
    if probability >= 0.55:
        return "adopt"
    if probability >= 0.45:
        return "uncertain"
    return "reject"


def clamp_probability_value(value: Any) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError):
        probability = 0.0
    return min(max(probability, 0.0), 1.0)


def normalize_llm_adjustment_level(
    value: Any,
    stance: Any = None,
) -> float:
    try:
        level = float(value)
    except (TypeError, ValueError):
        level = LLM_STANCE_LEVELS.get(str(stance or "").strip().lower(), 0.0)
    return round(min(max(level, -2.0), 2.0), 3)


def llm_stance_from_adjustment(level: Any) -> str:
    normalized = normalize_llm_adjustment_level(level)
    if normalized <= -1.5:
        return "strongly_negative"
    if normalized < -0.25:
        return "negative"
    if normalized < 0.25:
        return "neutral"
    if normalized < 1.5:
        return "positive"
    return "strongly_positive"


def llm_logit_adjustment(level: Any) -> float:
    normalized = normalize_llm_adjustment_level(level)
    magnitude = abs(normalized)
    adjustment = (
        magnitude * 0.35
        if magnitude <= 1.0
        else 0.35 + (magnitude - 1.0) * 0.45
    )
    return round(math.copysign(adjustment, normalized), 4) if normalized else 0.0


def apply_llm_residual(
    rule_probability: Any,
    adjustment_level: Any,
    quality_weight: Any = 1.0,
) -> float:
    probability = min(max(clamp_probability_value(rule_probability), 1e-6), 1.0 - 1e-6)
    try:
        weight = float(quality_weight)
    except (TypeError, ValueError):
        weight = 0.0
    weight = min(max(weight, 0.0), 1.0)
    rule_logit = math.log(probability / (1.0 - probability))
    adjusted_logit = rule_logit + llm_logit_adjustment(adjustment_level) * weight
    return round(1.0 / (1.0 + math.exp(-adjusted_logit)), 3)


def detect_stance_factor_warnings(
    adjustment_level: Any,
    drivers: list[str],
    barriers: list[str],
) -> list[str]:
    level = normalize_llm_adjustment_level(adjustment_level)
    driver_count = len(set(drivers))
    barrier_count = len(set(barriers))
    warning = (
        level < 0 and driver_count > barrier_count
    ) or (
        level > 0 and barrier_count > driver_count
    ) or (
        level <= -1.5 and barrier_count <= driver_count
    ) or (
        level >= 1.5 and driver_count <= barrier_count
    ) or (
        abs(level) < 0.25 and abs(driver_count - barrier_count) >= 2
    )
    if not warning:
        return []
    return [
        "LLM stance 与其列出的 drivers/barriers 净方向不一致，残差权重已限制。"
    ]


def calculate_quality_gated_blend(
    status: str,
    consistency: str,
    reason_warning_count: int,
    factor_warning_count: int,
    stability: dict[str, Any] | None = None,
    coherence_warning_count: int = 0,
    residual_mode: bool = False,
) -> dict[str, Any]:
    if status != "ok":
        llm_weight = 0.0
        quality = "rule_fallback"
    else:
        llm_weight = 0.45
        quality = "full_quality_weight"

    warning_count = (
        reason_warning_count
        + factor_warning_count
        + coherence_warning_count
    )
    if warning_count and llm_weight:
        llm_weight = min(llm_weight, 0.30) * (0.85 ** warning_count)
        quality = "quality_warning_reduced"
    if coherence_warning_count and llm_weight:
        llm_weight = min(llm_weight, 0.10)
        quality = "coherence_warning_reduced"
    stability = stability or {}
    stability_std = float(
        stability.get("probability_standard_deviation", 0.0) or 0.0
    )
    if llm_weight and (
        stability.get("label_flip")
        or stability.get("stance_flip")
        or stability_std > 0.08
    ):
        llm_weight = min(llm_weight, 0.20)
        quality = "unstable_repeat_reduced"
    elif llm_weight and stability_std > 0.03:
        llm_weight = min(llm_weight, 0.30)
        quality = "mixed_repeat_reduced"
    llm_weight = round(llm_weight, 3)
    return {
        "version": (
            LLM_RESIDUAL_BLEND_VERSION
            if residual_mode
            else LLM_LEGACY_BLEND_VERSION
        ),
        "quality": quality,
        "rule_weight": round(1.0 - llm_weight, 3),
        "llm_weight": llm_weight,
    }


def trait_value_level(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.5
    if number > 0.55:
        return "high"
    if number < 0.45:
        return "low"
    return "medium"


def build_trait_interpretations(traits: dict[str, Any]) -> dict[str, dict[str, Any]]:
    interpretations: dict[str, dict[str, Any]] = {}
    for name, metadata in TRAIT_DECISION_METADATA.items():
        value = float(traits.get(name, 0.5))
        level = trait_value_level(value)
        if level == "medium":
            effect = "neutral_or_context_dependent"
        elif (level == "high") == bool(metadata["positive"]):
            effect = "adoption_driver"
        else:
            effect = "adoption_barrier"
        interpretations[name] = {
            "value": round(value, 3),
            "level": level,
            "effect": effect,
            "definition": (
                "higher values usually support adoption"
                if metadata["positive"]
                else "higher values usually increase adoption resistance"
            ),
        }
    return interpretations


def normalize_factor_attributions(
    traits: dict[str, Any],
    drivers: list[Any],
    barriers: list[Any],
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    normalized_drivers: list[str] = []
    normalized_barriers: list[str] = []
    corrections: list[dict[str, str]] = []

    interpretations = build_trait_interpretations(traits)

    def canonical_factor_label(label: str) -> str:
        for suffix, prefix in (("_high", "high_"), ("_low", "low_")):
            if label.endswith(suffix):
                trait_name = label[: -len(suffix)]
                if trait_name in TRAIT_DECISION_METADATA:
                    return f"{prefix}{trait_name}"
        return label

    def claimed_trait_level(label: str) -> tuple[str, str] | None:
        for level in ("high", "low"):
            prefix = f"{level}_"
            if label.startswith(prefix):
                trait_name = label[len(prefix) :]
                if trait_name in TRAIT_DECISION_METADATA:
                    return trait_name, level
        return None

    def factor_side(label: str, original_side: str) -> str:
        if label in KNOWN_ADOPTION_DRIVERS:
            return "drivers"
        if label in KNOWN_ADOPTION_BARRIERS:
            return "barriers"
        if label in TRAIT_DECISION_METADATA:
            interpretation = interpretations.get(label, {})
            effect = interpretation.get("effect")
            if effect == "adoption_driver":
                return "drivers"
            if effect == "adoption_barrier":
                return "barriers"
        return original_side

    removed_invalid_factor = False
    for original_side, values in (("drivers", drivers), ("barriers", barriers)):
        for value in values:
            raw_label = str(value).strip()
            if not raw_label:
                continue
            label = canonical_factor_label(raw_label)
            if label != raw_label:
                corrections.append(
                    {"label": raw_label, "from": raw_label, "to": label}
                )
            claimed_level = claimed_trait_level(label)
            if claimed_level:
                trait_name, stated_level = claimed_level
                actual_level = str(interpretations[trait_name]["level"])
                if actual_level != stated_level:
                    removed_invalid_factor = True
                    corrections.append(
                        {
                            "label": label,
                            "from": original_side,
                            "to": "excluded_trait_level_mismatch",
                        }
                    )
                    continue
            target_side = factor_side(label, original_side)
            target = (
                normalized_drivers if target_side == "drivers" else normalized_barriers
            )
            if label not in target:
                target.append(label)
            if target_side != original_side:
                corrections.append(
                    {
                        "label": label,
                        "from": original_side,
                        "to": target_side,
                    }
                )

    if removed_invalid_factor:
        ranked_traits = sorted(
            interpretations.items(),
            key=lambda item: abs(float(item[1]["value"]) - 0.5),
            reverse=True,
        )
        for trait_name, interpretation in ranked_traits:
            level = str(interpretation["level"])
            effect = str(interpretation["effect"])
            if level == "medium" or effect == "neutral_or_context_dependent":
                continue
            label = f"{level}_{trait_name}"
            target = (
                normalized_drivers
                if effect == "adoption_driver"
                else normalized_barriers
            )
            if label not in target:
                target.append(label)
                corrections.append(
                    {
                        "label": label,
                        "from": "structured_traits",
                        "to": "drivers" if target is normalized_drivers else "barriers",
                    }
                )
            if len(normalized_drivers) + len(normalized_barriers) >= 3:
                break
    return normalized_drivers[:6], normalized_barriers[:6], corrections


def normalize_scenario_factor_attributions(
    scenario_profile: dict[str, Any],
    drivers: list[str],
    barriers: list[str],
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    if not scenario_profile:
        return drivers, barriers, []
    valid_by_factor = {
        "free_trial": bool(scenario_profile.get("trial_available")),
        "promotion_incentive": float(scenario_profile.get("promotion_strength", 0.0) or 0.0) > 0,
        "refund_guarantee": (
            scenario_profile.get("refund_guarantee_days") is not None
            or "refund_guarantee" in scenario_profile.get("promotion_types", [])
        ),
        "financial_market_risk": float(scenario_profile.get("financial_market_risk", 0.0) or 0.0) > 0,
        "liquidity_constraint": float(scenario_profile.get("liquidity_constraint", 0.0) or 0.0) > 0,
        "leverage_risk": float(scenario_profile.get("leverage_intensity", 0.0) or 0.0) > 0,
        "financial_assurance": float(scenario_profile.get("financial_assurance", 0.0) or 0.0) > 0,
        "weak_financial_assurance": bool(scenario_profile.get("financial_context_active"))
        and float(scenario_profile.get("financial_assurance", 0.0) or 0.0) < 0.35,
        "privacy_risk": float(scenario_profile.get("privacy_intensity", 0.0) or 0.0) > 0,
        "high_privacy_concern": float(scenario_profile.get("privacy_intensity", 0.0) or 0.0) > 0,
        "low_privacy_concern": float(scenario_profile.get("privacy_intensity", 0.0) or 0.0) > 0,
    }
    corrections: list[dict[str, str]] = []

    def filter_values(values: list[str], side: str) -> list[str]:
        filtered = []
        for label in values:
            if label in valid_by_factor and not valid_by_factor[label]:
                corrections.append(
                    {
                        "label": label,
                        "from": side,
                        "to": "excluded_scenario_mismatch",
                    }
                )
                continue
            filtered.append(label)
        return filtered

    return (
        filter_values(drivers, "drivers"),
        filter_values(barriers, "barriers"),
        corrections,
    )


def _reason_value_markers(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    try:
        number = float(value)
    except (TypeError, ValueError):
        return (str(value).lower(),)
    markers = {f"{number:g}", f"{number:.1f}", f"{number:.2f}"}
    if number.is_integer():
        markers.add(str(int(number)))
    return tuple(sorted(markers))


def build_reason_quality_requirements(
    scenario_profile: dict[str, Any],
    traits: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not scenario_profile:
        return []
    traits = traits or {}
    requirements: list[dict[str, Any]] = []
    financial_scope = str(
        scenario_profile.get("financial_context_scope")
        or (
            "financial_management_tool"
            if scenario_profile.get("financial_product_type") == "financial_management"
            else "financial_product"
            if scenario_profile.get("financial_context_active")
            else "not_financial"
        )
    )
    privacy_relevant = max(
        float(traits.get("privacy_concern", 0.5) or 0.5),
        float(traits.get("trust_need", 0.5) or 0.5),
    ) >= 0.45
    risk_relevant = float(traits.get("risk_aversion", 0.5) or 0.5) >= 0.45
    price_relevant = float(traits.get("price_sensitivity", 0.5) or 0.5) >= 0.45

    if (
        financial_scope in {"financial_management_tool", "payment_service"}
        and float(scenario_profile.get("privacy_intensity", 0.0) or 0.0) >= 0.35
        and privacy_relevant
    ):
        requirements.append(
            {
                "code": "financial_data_privacy",
                "description": "说明数据授权、隐私保护或安全条件",
                "marker_groups": [
                    (
                        "隐私", "数据", "账单", "银行卡", "授权", "加密",
                        "第三方", "安全", "privacy", "data", "encryption",
                    )
                ],
                "warning": "财务管理工具理由未说明数据授权、隐私或安全条件。",
            }
        )
    elif financial_scope == "financial_product" and risk_relevant:
        financial_checks = (
            (
                "financial_market_risk",
                float(scenario_profile.get("financial_market_risk", 0.0) or 0.0),
                ("市场风险", "波动", "亏损", "非保本", "风险", "market risk", "volatility"),
                "金融场景理由未引用已提供的市场风险条件。",
            ),
            (
                "liquidity_constraint",
                float(scenario_profile.get("liquidity_constraint", 0.0) or 0.0),
                ("流动性", "锁定", "封闭", "赎回", "提现", "liquidity", "lock"),
                "金融场景理由未引用已提供的流动性条件。",
            ),
            (
                "leverage_risk",
                float(scenario_profile.get("leverage_intensity", 0.0) or 0.0),
                ("杠杆", "leverage"),
                "金融场景理由未引用已提供的杠杆条件。",
            ),
        )
        for code, intensity, markers, warning in financial_checks:
            if intensity > 0.15:
                requirements.append(
                    {
                        "code": code,
                        "description": warning.removesuffix("。"),
                        "marker_groups": [markers],
                        "warning": warning,
                    }
                )
        assurance = float(
            scenario_profile.get("financial_assurance", 0.0) or 0.0
        )
        if assurance > 0.15 and privacy_relevant:
            requirements.append(
                {
                    "code": "financial_assurance",
                    "description": "说明持牌、监管、托管或本金保障",
                    "marker_groups": [
                        (
                            "持牌", "监管", "托管", "保本", "本金保障",
                            "存款保险", "合规", "assurance", "regulated",
                        )
                    ],
                    "warning": "金融场景理由未引用已提供的合规或保障条件。",
                }
            )

    promotion_strength = float(
        scenario_profile.get("promotion_strength", 0.0) or 0.0
    )
    if promotion_strength > 0 and price_relevant:
        introductory_price = scenario_profile.get("introductory_price_amount")
        regular_price = scenario_profile.get("regular_monthly_price")
        if introductory_price is not None and regular_price is not None:
            requirements.append(
                {
                    "code": "introductory_and_long_term_price",
                    "description": "同时说明首期优惠与优惠结束后的长期价格",
                    "marker_groups": [
                        (
                            "首月", "首期", "优惠", "促销", "折扣",
                            "introductory", "promotion",
                        ),
                        _reason_value_markers(introductory_price),
                        (
                            "恢复", "之后", "长期", "正常价格", "续费",
                            "后续", "regular", "long-term",
                        ),
                        _reason_value_markers(regular_price),
                    ],
                    "warning": "促销场景理由未同时说明首期优惠与恢复后的长期价格。",
                }
            )
        elif scenario_profile.get("trial_available"):
            requirements.append(
                {
                    "code": "free_trial",
                    "description": "说明免费试用对首次尝试门槛的影响",
                    "marker_groups": [("试用", "免费体验", "trial")],
                    "warning": "促销场景理由未引用已提供的免费试用条件。",
                }
            )
        elif (
            scenario_profile.get("refund_guarantee_days") is not None
            or "refund_guarantee"
            in scenario_profile.get("promotion_types", [])
        ):
            requirements.append(
                {
                    "code": "refund_guarantee",
                    "description": "说明退款保障对决策风险的影响",
                    "marker_groups": [("退款", "refund")],
                    "warning": "促销场景理由未引用已提供的退款保障。",
                }
            )
    return requirements


def detect_reason_structure_warnings(reason: str) -> list[str]:
    text = str(reason or "").strip()
    chinese_characters = re.findall(r"[\u4e00-\u9fff]", text)
    looks_like_label_list = (
        len(chinese_characters) < 4
        and ("_" in text or "," in text or "，" in text)
    )
    if not text or text in {"未提供理由。", "模型未提供解释。"} or looks_like_label_list:
        return ["理由过短或仅包含标签，未形成可解释的自然语言判断。"]
    return []


def detect_reason_agent_evidence_warnings(
    traits: dict[str, Any], reason: str
) -> list[str]:
    available_traits = {
        name: float(value)
        for name, value in traits.items()
        if name in TRAIT_DECISION_METADATA
        and isinstance(value, (int, float))
    }
    if len(available_traits) < 2:
        return []
    text = str(reason or "").lower()
    referenced = 0
    for name, value in available_traits.items():
        metadata = TRAIT_DECISION_METADATA[name]
        name_markers = (name, metadata["label"], *metadata["aliases"])
        value_markers = _reason_value_markers(value)
        if any(str(marker).lower() in text for marker in name_markers) and any(
            marker in text for marker in value_markers
        ):
            referenced += 1
    if referenced < 2:
        return ["理由未引用至少两个本 Agent 的具体 trait 名称与数值。"]
    return []


def detect_reason_scenario_context_warnings(
    scenario_profile: dict[str, Any],
    reason: str,
    traits: dict[str, Any] | None = None,
) -> list[str]:
    if not scenario_profile:
        return []
    text = str(reason or "").lower()
    warnings: list[str] = []
    for requirement in build_reason_quality_requirements(
        scenario_profile, traits
    ):
        marker_groups = requirement.get("marker_groups") or []
        if any(
            not any(str(marker).lower() in text for marker in marker_group)
            for marker_group in marker_groups
        ):
            warnings.append(str(requirement["warning"]))
    return warnings


def detect_reason_trait_direction_warnings(
    traits: dict[str, Any], reason: str
) -> list[str]:
    high_markers = ("较高", "偏高", "很高", "较强", "强烈", "高")
    low_markers = ("较低", "偏低", "很低", "较弱", "不敏感", "低")
    reason_text = str(reason or "")
    warnings: list[str] = []
    for name, metadata in TRAIT_DECISION_METADATA.items():
        level = trait_value_level(traits.get(name, 0.5))
        for alias in metadata["aliases"]:
            escaped_alias = re.escape(alias)
            nearby_prefix = rf"(?:{'|'.join(map(re.escape, high_markers + low_markers))})(?:的)?{escaped_alias}"
            nearby_suffix = rf"{escaped_alias}(?:程度|水平|倾向|需求|担忧|敏感性|性|度)?(?:为|是|达到|呈现|表现为)?(?:{'|'.join(map(re.escape, high_markers + low_markers))})"
            descriptions = re.findall(
                rf"{nearby_prefix}|{nearby_suffix}",
                reason_text,
            )
            if not descriptions:
                continue
            describes_high = any(
                marker in description
                for description in descriptions
                for marker in high_markers
            )
            describes_low = any(
                marker in description
                for description in descriptions
                for marker in low_markers
            )
            if (level == "high" and describes_low) or (
                level == "low" and describes_high
            ):
                warnings.append(
                    f"{metadata['label']}的文字方向与数值 {float(traits.get(name, 0.5)):.3f} 不一致。"
                )
            elif level == "medium" and (describes_high or describes_low):
                warnings.append(
                    f"{metadata['label']}数值 {float(traits.get(name, 0.5)):.3f} 接近中性，不应表述为明显偏高或偏低。"
                )
            break
    return list(dict.fromkeys(warnings))


def build_structured_final_reason(decision: dict[str, Any]) -> str:
    rule_probability = float(decision.get("deterministic_probability", 0.0))
    llm_probability = float(decision.get("llm_probability", 0.0))
    hybrid_probability = float(decision.get("hybrid_probability", 0.0))
    rule_weight = float(decision.get("blend_rule_weight", 0.55))
    llm_weight = float(decision.get("blend_llm_weight", 0.45))
    residual_mode = (
        decision.get("blend_version") == LLM_RESIDUAL_BLEND_VERSION
        or decision.get("llm_adjustment_level") is not None
    )
    final_decision = classify_adoption_probability(hybrid_probability)
    decision_label = {
        "adopt": "采用",
        "uncertain": "不确定",
        "reject": "拒绝",
    }[final_decision]
    traits = decision.get("traits") or {}
    ranked_traits = sorted(
        (
            (name, float(traits.get(name, 0.5)))
            for name in TRAIT_DECISION_METADATA
            if name in traits
        ),
        key=lambda item: abs(item[1] - 0.5),
        reverse=True,
    )[:3]
    trait_parts = []
    for name, value in ranked_traits:
        metadata = TRAIT_DECISION_METADATA[name]
        level = trait_value_level(value)
        if level == "medium":
            interpretation = "接近中性"
        elif (level == "high") == bool(metadata["positive"]):
            interpretation = "形成驱动"
        else:
            interpretation = "形成阻力"
        trait_parts.append(
            f"{metadata['label']} {value:.3f}（{interpretation}）"
        )
    trait_text = "；".join(trait_parts) if trait_parts else "无可用结构化 traits"
    if residual_mode:
        adjustment_level = float(decision.get("llm_adjustment_level", 0.0))
        stance = str(
            decision.get("llm_stance")
            or llm_stance_from_adjustment(adjustment_level)
        )
        full_delta = llm_probability - rule_probability
        effective_delta = hybrid_probability - rule_probability
        return (
            f"Rule {rule_probability:.1%} + LLM stance {stance} "
            f"({adjustment_level:+.1f}，完整残差 {full_delta:+.1%}) × "
            f"质量权重 {llm_weight:.1%} = Hybrid {hybrid_probability:.1%}"
            f"（有效修正 {effective_delta:+.1%}），因此最终决策为{decision_label}。"
            f"结构化特征依据：{trait_text}。"
        )
    return (
        f"Rule {rule_probability:.1%} × {rule_weight:.1%} + "
        f"LLM {llm_probability:.1%} × {llm_weight:.1%} "
        f"= Hybrid {hybrid_probability:.1%}，因此最终决策为{decision_label}。"
        f"结构化特征依据：{trait_text}。"
    )


def normalize_llm_decision_record(decision: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(decision)
    raw_response = normalized.get("raw_response") or {}
    if "llm_raw_decision" in normalized:
        raw_label_value = normalized.get("llm_raw_decision")
    elif isinstance(raw_response, dict) and "decision" in raw_response:
        raw_label_value = raw_response.get("decision")
    elif "llm_decision" not in normalized and "final_decision" not in normalized:
        raw_label_value = normalized.get("decision")
    else:
        raw_label_value = ""
    raw_label = str(raw_label_value or "").strip().lower()
    if raw_label == "missing":
        raw_label = ""
    rule_decision = classify_adoption_probability(
        normalized.get("deterministic_probability", 0.0)
    )
    rule_probability = float(normalized.get("deterministic_probability", 0.0))
    residual_mode = (
        normalized.get("llm_adjustment_level") is not None
        or normalized.get("adjustment_level") is not None
        or normalized.get("blend_version") == LLM_RESIDUAL_BLEND_VERSION
    )
    adjustment_level = normalize_llm_adjustment_level(
        normalized.get(
            "llm_adjustment_level",
            normalized.get("adjustment_level"),
        ),
        normalized.get("llm_stance", normalized.get("stance")),
    )
    llm_stance = llm_stance_from_adjustment(adjustment_level)
    llm_probability = (
        apply_llm_residual(rule_probability, adjustment_level)
        if residual_mode
        else float(normalized.get("llm_probability", 0.0))
    )
    llm_decision = classify_adoption_probability(llm_probability)
    if residual_mode and not raw_label:
        consistency = "stance_derived"
    elif not raw_label:
        consistency = "probability_derived"
    elif raw_label not in VALID_AGENT_DECISIONS:
        consistency = "invalid_raw_label_ignored"
    elif raw_label != llm_decision:
        consistency = "raw_label_ignored"
    else:
        consistency = "raw_label_matches_probability"
    llm_reason = str(
        normalized.get("llm_reason")
        or normalized.get("reason")
        or "模型未提供解释。"
    )
    scenario_profile = normalized.get("scenario_profile") or {}
    reason_warnings = detect_reason_structure_warnings(llm_reason)
    if normalized.get("reason_evidence_required"):
        reason_warnings.extend(
            detect_reason_agent_evidence_warnings(
                normalized.get("traits") or {}, llm_reason
            )
        )
    reason_warnings.extend(
        detect_reason_trait_direction_warnings(
            normalized.get("traits") or {}, llm_reason
        )
    )
    reason_warnings.extend(
        detect_reason_scenario_context_warnings(
            scenario_profile,
            llm_reason,
            normalized.get("traits") or {},
        )
    )
    drivers, barriers, factor_corrections = normalize_factor_attributions(
        normalized.get("traits") or {},
        normalized.get("drivers") or [],
        normalized.get("barriers") or [],
    )
    drivers, barriers, scenario_factor_corrections = normalize_scenario_factor_attributions(
        scenario_profile,
        drivers,
        barriers,
    )
    factor_corrections.extend(scenario_factor_corrections)
    factor_warnings = [
        f"因素 {item['label']} 与对应 trait 数值等级不一致，已移除并使用结构化 traits 纠正。"
        for item in factor_corrections
        if item.get("to") == "excluded_trait_level_mismatch"
    ]
    factor_warnings.extend(
        f"因素 {item['label']} 与结构化场景不一致，已移除。"
        for item in scenario_factor_corrections
    )
    stance_factor_warnings = (
        detect_stance_factor_warnings(
            adjustment_level,
            drivers,
            barriers,
        )
        if residual_mode
        else []
    )
    blend = calculate_quality_gated_blend(
        str(normalized.get("status", "ok")),
        consistency,
        len(reason_warnings),
        len(factor_warnings),
        normalized.get("llm_stability"),
        coherence_warning_count=len(stance_factor_warnings),
        residual_mode=residual_mode,
    )
    hybrid_before_quality_gate = (
        apply_llm_residual(rule_probability, adjustment_level, 0.45)
        if residual_mode
        else float(
            normalized.get(
                "hybrid_probability_before_quality_gate",
                normalized.get(
                    "hybrid_probability",
                    rule_probability * 0.55 + llm_probability * 0.45,
                ),
            )
        )
    )
    hybrid_probability = (
        apply_llm_residual(
            rule_probability,
            adjustment_level,
            blend["llm_weight"],
        )
        if residual_mode
        else round(
            rule_probability * blend["rule_weight"]
            + llm_probability * blend["llm_weight"],
            3,
        )
    )
    final_decision = classify_adoption_probability(hybrid_probability)
    if consistency == "invalid_raw_label_ignored":
        warning = (
            f"LLM 原始标签“{raw_label}”无效，仅保留作审计；"
            f"后端按 LLM {llm_probability:.1%} 统一归类为 {llm_decision}，"
            "原始标签不参与权重或最终决策。"
        )
    elif consistency == "raw_label_ignored":
        warning = (
            f"LLM 原始标签 {raw_label} 仅保留作审计；"
            f"后端按 LLM {llm_probability:.1%} 统一归类为 {llm_decision}，"
            "原始标签不参与权重或最终决策。"
        )
    else:
        warning = ""
    reported_confidence = normalized.get("llm_reported_confidence")
    if reported_confidence is None:
        reported_confidence = float(normalized.get("confidence", 0.0))
    confidence_penalty = 1.0
    confidence_penalty *= 0.85 ** len(reason_warnings)
    confidence_penalty *= 0.85 ** len(factor_warnings)
    confidence_penalty *= 0.75 ** len(stance_factor_warnings)
    normalized.update(
        {
            "rule_decision": rule_decision,
            "llm_raw_decision": raw_label or "missing",
            "llm_probability": round(llm_probability, 3),
            "llm_decision": llm_decision,
            "llm_stance": llm_stance if residual_mode else None,
            "llm_adjustment_level": (
                adjustment_level if residual_mode else None
            ),
            "llm_logit_adjustment": (
                llm_logit_adjustment(adjustment_level)
                if residual_mode
                else None
            ),
            "llm_full_residual_delta": (
                round(llm_probability - rule_probability, 3)
                if residual_mode
                else None
            ),
            "llm_effective_residual_delta": (
                round(hybrid_probability - rule_probability, 3)
                if residual_mode
                else None
            ),
            "hybrid_probability_before_quality_gate": round(
                hybrid_before_quality_gate, 3
            ),
            "hybrid_probability": hybrid_probability,
            "blend_version": blend["version"],
            "blend_quality": blend["quality"],
            "blend_rule_weight": blend["rule_weight"],
            "blend_llm_weight": blend["llm_weight"],
            "final_decision": final_decision,
            "decision": final_decision,
            "decision_consistency": consistency,
            "decision_warning": warning,
            "llm_reason": llm_reason,
            "reason_warnings": reason_warnings,
            "drivers": drivers,
            "barriers": barriers,
            "factor_attribution_corrections": factor_corrections,
            "factor_warnings": factor_warnings,
            "stance_factor_warnings": stance_factor_warnings,
            "coherence_warnings": stance_factor_warnings,
            "llm_reported_confidence": round(float(reported_confidence), 3),
            "confidence_penalty": round(float(confidence_penalty), 3),
            "confidence": round(
                float(reported_confidence) * float(confidence_penalty), 3
            ),
            "rule_llm_probability_delta": round(
                llm_probability - rule_probability,
                3,
            ),
            "llm_matches_rule_probability": (
                False
                if residual_mode
                else abs(llm_probability - rule_probability) < 0.0005
            ),
        }
    )
    normalized["final_reason"] = build_structured_final_reason(normalized)
    return normalized


def normalize_llm_agent_simulation_result(
    result: dict[str, Any],
) -> dict[str, Any]:
    normalized = dict(result)
    decisions = [
        normalize_llm_decision_record(item)
        for item in normalized.get("decisions", [])
    ]
    normalized["decisions"] = decisions
    total_weight = sum(
        float(item.get("represented_weight", 0.0)) for item in decisions
    )
    decision_weights: dict[str, float] = {}
    for item in decisions:
        label = item["final_decision"]
        decision_weights[label] = decision_weights.get(label, 0.0) + float(
            item.get("represented_weight", 0.0)
        )
    normalized["decision_distribution"] = [
        {
            "label": label,
            "weight": round(weight, 3),
            "share": round(weight / total_weight, 4) if total_weight else 0.0,
        }
        for label, weight in sorted(
            decision_weights.items(), key=lambda item: item[1], reverse=True
        )
    ]
    normalized["decision_mismatch_count"] = sum(
        1
        for item in decisions
        if item.get("decision_consistency")
        in {"raw_label_ignored", "invalid_raw_label_ignored"}
    )
    normalized["reason_warning_count"] = sum(
        len(item.get("reason_warnings") or []) for item in decisions
    )
    normalized["factor_warning_count"] = sum(
        len(item.get("factor_warnings") or []) for item in decisions
    )
    normalized["coherence_warning_count"] = sum(
        len(item.get("coherence_warnings") or []) for item in decisions
    )
    normalized["factor_attribution_correction_count"] = sum(
        len(item.get("factor_attribution_corrections") or [])
        for item in decisions
    )
    sample_weight = sum(
        float(item.get("represented_weight", 0.0)) for item in decisions
    )
    normalized["top_drivers"] = build_weighted_factor_labels(
        decisions, "drivers", sample_weight
    )[:8]
    normalized["top_barriers"] = build_weighted_factor_labels(
        decisions, "barriers", sample_weight
    )[:8]
    successful_decisions = [
        item for item in decisions if item.get("status", "ok") == "ok"
    ]
    reason_issue_agent_count = sum(
        1 for item in successful_decisions if item.get("reason_warnings")
    )
    factor_issue_agent_count = sum(
        1 for item in successful_decisions if item.get("factor_warnings")
    )
    coherence_issue_agent_count = sum(
        1 for item in successful_decisions if item.get("coherence_warnings")
    )
    stability_issue_agent_count = sum(
        1
        for item in successful_decisions
        if item.get("llm_stability", {}).get("label_flip")
        or item.get("llm_stability", {}).get("stance_flip")
        or float(
            item.get("llm_stability", {}).get(
                "probability_standard_deviation", 0.0
            )
            or 0.0
        )
        > 0.08
    )
    stability_repeats = int(
        normalized.get("llm_stability", {}).get("repeats", 1) or 1
    )
    stability_assessment = (
        "unavailable"
        if stability_repeats < 2
        else "review_required"
        if stability_issue_agent_count
        else "stable"
    )
    normalized["reason_issue_agent_count"] = reason_issue_agent_count
    normalized["factor_issue_agent_count"] = factor_issue_agent_count
    normalized["coherence_issue_agent_count"] = coherence_issue_agent_count
    normalized["stability_issue_agent_count"] = stability_issue_agent_count
    normalized["stability_assessment"] = stability_assessment
    identical_count = sum(
        1
        for item in successful_decisions
        if item.get("llm_matches_rule_probability")
    )
    identical_rate = (
        identical_count / len(successful_decisions)
        if successful_decisions
        else 0.0
    )
    non_independent = len(successful_decisions) >= 3 and identical_rate >= 0.8
    if non_independent:
        decisions = [
            {
                **item,
                "independence_penalty": 0.7,
                "confidence": round(float(item.get("confidence", 0.0)) * 0.7, 3),
            }
            for item in decisions
        ]
        normalized["decisions"] = decisions
    else:
        normalized["decisions"] = [
            {**item, "independence_penalty": 1.0} for item in decisions
        ]
        decisions = normalized["decisions"]
    normalized["rule_llm_identical_count"] = identical_count
    normalized["rule_llm_identical_rate"] = round(identical_rate, 4)
    normalized["rule_llm_compared_count"] = len(successful_decisions)
    normalized["llm_signal_quality"] = (
        "non_independent_rule_copy" if non_independent else "independent_or_mixed"
    )
    normalized["independence_warning"] = (
        "LLM 概率与 Rule 概率在绝大多数 Agent 上完全相同，"
        "本轮 LLM 可能复制了规则信号，不能视为独立判断。"
        if non_independent
        else None
    )
    quality_issue_count = sum(
        1
        for item in successful_decisions
        if item.get("reason_warnings")
        or item.get("factor_warnings")
        or item.get("coherence_warnings")
        or item.get("llm_stability", {}).get("label_flip")
        or item.get("llm_stability", {}).get("stance_flip")
        or float(
            item.get("llm_stability", {}).get(
                "probability_standard_deviation", 0.0
            )
            or 0.0
        )
        > 0.08
    )
    quality_issue_rate = (
        quality_issue_count / len(successful_decisions)
        if successful_decisions
        else 0.0
    )
    if not successful_decisions:
        output_quality = "unavailable"
    elif quality_issue_rate >= 0.5:
        output_quality = "review_required"
    elif quality_issue_rate > 0:
        output_quality = "mixed"
    else:
        output_quality = "clean"
    normalized["llm_output_quality"] = output_quality
    normalized["llm_output_quality_issue_count"] = quality_issue_count
    normalized["llm_output_quality_issue_rate"] = round(quality_issue_rate, 4)
    normalized["output_quality_warning"] = (
        f"质量复核：原因问题 {reason_issue_agent_count}/{len(successful_decisions)}，"
        f"因素问题 {factor_issue_agent_count}/{len(successful_decisions)}，"
        f"态度一致性问题 {coherence_issue_agent_count}/{len(successful_decisions)}，"
        + (
            f"稳定性未验证（仅 {stability_repeats} 次运行）；"
            if stability_assessment == "unavailable"
            else f"稳定性问题 {stability_issue_agent_count}/{len(successful_decisions)}；"
        )
        +
        "Hybrid 结果可用于探索，但应复核后再用于决策。"
        if output_quality == "review_required"
        else None
    )
    def weighted_average(field: str) -> float:
        if not total_weight:
            return 0.0
        return round(
            sum(
                float(item.get(field, 0.0))
                * float(item.get("represented_weight", 0.0))
                for item in decisions
            )
            / total_weight,
            4,
        )

    sample_rule_probability = weighted_average("deterministic_probability")
    llm_probability = weighted_average("llm_probability")
    hybrid_probability = weighted_average("hybrid_probability")
    effective_llm_weight = weighted_average("blend_llm_weight")
    residual_mode = any(
        item.get("blend_version") == LLM_RESIDUAL_BLEND_VERSION
        for item in decisions
    )
    normalized["sample_deterministic_probability"] = sample_rule_probability
    normalized["llm_probability"] = llm_probability
    normalized["hybrid_probability"] = hybrid_probability
    normalized["sample_hybrid_vs_rule_delta"] = round(
        hybrid_probability - sample_rule_probability,
        4,
    )
    normalized["hybrid_vs_rule_delta"] = round(
        hybrid_probability
        - float(normalized.get("rule_baseline_probability", sample_rule_probability)),
        4,
    )
    normalized["blend"] = {
        "version": (
            LLM_RESIDUAL_BLEND_VERSION
            if residual_mode
            else LLM_LEGACY_BLEND_VERSION
        ),
        "deterministic": round(1.0 - effective_llm_weight, 4),
        "llm": effective_llm_weight,
        "maximum_llm_weight": 0.45,
        "interpretation": (
            "Rule probability plus quality-weighted bounded LLM log-odds residual."
            if residual_mode
            else "Legacy weighted average of Rule and absolute LLM probabilities."
        ),
    }
    population_weight = float(normalized.get("total_population_weight", 0.0) or 0.0)
    if not population_weight:
        coverage = float(normalized.get("sample_population_coverage", 0.0) or 0.0)
        population_weight = total_weight / coverage if coverage else 0.0
    if population_weight:
        normalized["total_population_weight"] = round(population_weight, 3)
        normalized["estimated_adopters"] = round(
            population_weight * hybrid_probability, 1
        )
    normalized["weighted_confidence"] = (
        round(
            sum(
                float(item.get("confidence", 0.0))
                * float(item.get("represented_weight", 0.0))
                for item in decisions
            )
            / total_weight,
            4,
        )
        if total_weight
        else 0.0
    )
    return normalized


def build_weighted_factor_labels(
    decisions: list[dict[str, Any]],
    field: str,
    sample_weight: float | None = None,
) -> list[dict[str, Any]]:
    total_weight = (
        float(sample_weight)
        if sample_weight is not None
        else sum(float(item.get("represented_weight", 0.0)) for item in decisions)
    )
    label_weights: dict[str, float] = {}
    label_agents: dict[str, list[dict[str, Any]]] = {}
    for item in decisions:
        weight = float(item.get("represented_weight", 0.0))
        for label in dict.fromkeys(str(value) for value in item.get(field, []) if str(value).strip()):
            label_weights[label] = label_weights.get(label, 0.0) + weight
            label_agents.setdefault(label, []).append(
                {
                    "agent_id": item.get("agent_id"),
                    "source_agent_id": item.get("source_agent_id", item.get("agent_id")),
                    "behavioral_variant": item.get("behavioral_variant"),
                    "behavioral_variant_label": item.get("behavioral_variant_label"),
                    "represented_weight": round(weight, 3),
                    "sample_weight_share": round(weight / total_weight, 4)
                    if total_weight
                    else 0.0,
                }
            )
    return [
        {
            "label": label,
            "weight": round(weight, 3),
            "share": round(weight / total_weight, 4) if total_weight else 0.0,
            "agent_count": len(label_agents.get(label, [])),
            "agents": label_agents.get(label, []),
        }
        for label, weight in sorted(
            label_weights.items(), key=lambda item: item[1], reverse=True
        )
    ]


def save_llm_agent_simulation(
    connection: sqlite3.Connection,
    simulation_id: str,
    model_name: str,
    requested_sample_size: int,
    decisions: list[dict[str, Any]],
    sampling_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    simulation = get_simulation(connection, simulation_id)
    if simulation is None:
        return None
    decisions = [normalize_llm_decision_record(item) for item in decisions]
    created_at = datetime.now(timezone.utc).isoformat()
    llm_run_id = stable_id("llmrun", simulation_id, model_name, created_at)
    sample_weight = sum(float(item.get("represented_weight", 0.0)) for item in decisions)

    def weighted_average(field: str) -> float:
        if sample_weight <= 0:
            return 0.0
        return round(
            sum(float(item.get(field, 0.0)) * float(item.get("represented_weight", 0.0)) for item in decisions)
            / sample_weight,
            4,
        )

    decision_weights: dict[str, float] = {}
    for item in decisions:
        weight = float(item.get("represented_weight", 0.0))
        decision = item.get("decision", "uncertain")
        decision_weights[decision] = decision_weights.get(decision, 0.0) + weight

    def weighted_labels(values: dict[str, float]) -> list[dict[str, Any]]:
        return [
            {"label": label, "weight": round(weight, 3), "share": round(weight / sample_weight, 4) if sample_weight else 0.0}
            for label, weight in sorted(values.items(), key=lambda item: item[1], reverse=True)
        ]

    deterministic_probability = weighted_average("deterministic_probability")
    llm_probability = weighted_average("llm_probability")
    hybrid_probability = weighted_average("hybrid_probability")
    total_weight = float(simulation.get("total_weight", 0.0))
    baseline_probability = float(simulation.get("adoption_probability", 0.0))
    success_count = sum(1 for item in decisions if item.get("status") == "ok")
    cohort = get_cohort(connection, simulation["cohort_id"])
    cohort_result = cohort.get("result", {}) if cohort else {}
    matched_parent_agents = int(cohort_result.get("matched_agents", 0) or 0)
    candidate_pool = cohort_result.get("sampling_candidates") or cohort_result.get(
        "sample_agents", []
    )
    retained_parent_agents = len(candidate_pool)
    source_agents_used = len(
        {item.get("source_agent_id", item.get("agent_id")) for item in decisions}
    )
    behavioral_variants_used = len(
        {item.get("behavioral_variant") for item in decisions if item.get("behavioral_variant")}
    )
    available_behavioral_personas = retained_parent_agents * len(BEHAVIORAL_PERSONAS)
    sampling_diagnostics = sampling_diagnostics or {}
    convergence = sampling_diagnostics.get("convergence", {})
    diversity_warning = None
    if matched_parent_agents < 3:
        diversity_warning = (
            "目标 Cohort 的基础人口 Agent 少于 3 个；行为 Persona 能增加决策差异，"
            "但不能替代更多人口分层。"
        )
    elif len(decisions) < 3:
        diversity_warning = "实际运行 Persona 少于 3 个，结果对单个决策较敏感。"
    result = normalize_llm_agent_simulation_result({
        "llm_run_id": llm_run_id,
        "simulation_id": simulation_id,
        "cohort_id": simulation["cohort_id"],
        "model_name": model_name,
        "requested_sample_size": requested_sample_size,
        "actual_sample_size": len(decisions),
        "completed_decisions": len(decisions),
        "llm_success_count": success_count,
        "fallback_count": len(decisions) - success_count,
        "sample_weight": round(sample_weight, 3),
        "total_population_weight": round(total_weight, 3),
        "sample_population_coverage": round(sample_weight / total_weight, 4) if total_weight else 0.0,
        "matched_parent_agents": matched_parent_agents,
        "retained_parent_agents": retained_parent_agents,
        "source_agents_used": source_agents_used,
        "source_agent_count_coverage": round(source_agents_used / matched_parent_agents, 4) if matched_parent_agents else 0.0,
        "candidate_pool_size": retained_parent_agents,
        "candidate_pool_coverage": round(source_agents_used / retained_parent_agents, 4) if retained_parent_agents else 0.0,
        "sampling_method": sampling_diagnostics.get(
            "method", "legacy_high_weight_sample"
        ),
        "sampling_strata_available": sampling_diagnostics.get("strata_available", 0),
        "selected_strata": sampling_diagnostics.get("selected_strata", 0),
        "sampling_dimensions": sampling_diagnostics.get("dimensions", []),
        "convergence": convergence,
        "llm_stability": sampling_diagnostics.get(
            "llm_stability",
            {
                "quality": "unavailable",
                "repeats": 1,
                "warning": "本轮没有重复运行 LLM，无法评估随机波动。",
            },
        ),
        "available_behavioral_personas": available_behavioral_personas,
        "behavioral_variants_used": behavioral_variants_used,
        "behavioral_variant_coverage": round(
            behavioral_variants_used / len(BEHAVIORAL_PERSONAS), 4
        ),
        "diversity_warning": diversity_warning,
        "rule_baseline_probability": round(baseline_probability, 4),
        "sample_deterministic_probability": deterministic_probability,
        "llm_probability": llm_probability,
        "hybrid_probability": hybrid_probability,
        "hybrid_vs_rule_delta": round(hybrid_probability - baseline_probability, 4),
        "estimated_adopters": round(total_weight * hybrid_probability, 1),
        "weighted_confidence": weighted_average("confidence"),
        "decision_distribution": weighted_labels(decision_weights),
        "top_barriers": build_weighted_factor_labels(
            decisions, "barriers", sample_weight
        )[:8],
        "top_drivers": build_weighted_factor_labels(
            decisions, "drivers", sample_weight
        )[:8],
        "blend": {
            "version": (
                LLM_RESIDUAL_BLEND_VERSION
                if any(
                    item.get("llm_adjustment_level") is not None
                    for item in decisions
                )
                else LLM_LEGACY_BLEND_VERSION
            ),
            "deterministic": weighted_average("blend_rule_weight"),
            "llm": weighted_average("blend_llm_weight"),
            "maximum_llm_weight": 0.45,
        },
        "decisions": decisions,
        "created_at": created_at,
    })
    final_prediction = {
        "source": (
            "llm_baseline_residual"
            if result.get("blend", {}).get("version")
            == LLM_RESIDUAL_BLEND_VERSION
            else "llm_hybrid"
        ),
        "adoption_probability": hybrid_probability,
        "estimated_adopters": round(total_weight * hybrid_probability, 1),
        "estimated_resistant": round(total_weight * (1.0 - hybrid_probability), 1),
        "rule_baseline_probability": round(baseline_probability, 4),
        "llm_probability": llm_probability,
    }
    existing_run = connection.execute(
        "SELECT llm_run_id FROM llm_agent_runs WHERE simulation_id = ?",
        (simulation_id,),
    ).fetchone()
    if existing_run is not None:
        connection.execute(
            "DELETE FROM llm_agent_decisions WHERE llm_run_id = ?",
            (existing_run["llm_run_id"],),
        )
        connection.execute(
            "DELETE FROM llm_agent_runs WHERE simulation_id = ?",
            (simulation_id,),
        )
    connection.execute(
        """
        INSERT INTO llm_agent_runs (
            llm_run_id, simulation_id, cohort_id, model_name,
            requested_sample_size, completed_decisions, result_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            llm_run_id,
            simulation_id,
            simulation["cohort_id"],
            model_name,
            requested_sample_size,
            len(decisions),
            json.dumps(result, ensure_ascii=False),
            created_at,
        ),
    )
    connection.executemany(
        """
        INSERT INTO llm_agent_decisions (
            decision_id, llm_run_id, agent_id, represented_weight,
            deterministic_probability, llm_probability, hybrid_probability,
            decision, willingness_to_pay, drivers_json, barriers_json,
            reason, confidence, status, raw_response_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                stable_id("decision", llm_run_id, item["agent_id"]),
                llm_run_id,
                item.get("source_agent_id", item["agent_id"]),
                item["represented_weight"],
                item["deterministic_probability"],
                item["llm_probability"],
                item["hybrid_probability"],
                item["decision"],
                item.get("willingness_to_pay"),
                json.dumps(item.get("drivers", []), ensure_ascii=False),
                json.dumps(item.get("barriers", []), ensure_ascii=False),
                item.get("reason", ""),
                item.get("confidence", 0.0),
                item.get("status", "fallback"),
                json.dumps(item.get("raw_response", {}), ensure_ascii=False),
                created_at,
            )
            for item in decisions
        ],
    )
    simulation_result = {key: value for key, value in simulation.items() if key not in {"simulation_id", "created_at"}}
    simulation_result["llm_agent_simulation"] = result
    simulation_result["final_prediction"] = final_prediction
    connection.execute(
        "UPDATE simulation_runs SET result_json = ? WHERE simulation_id = ?",
        (json.dumps(simulation_result, ensure_ascii=False), simulation_id),
    )
    connection.commit()
    return result


def get_llm_agent_simulation(
    connection: sqlite3.Connection,
    simulation_id: str,
) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT result_json
        FROM llm_agent_runs
        WHERE simulation_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (simulation_id,),
    ).fetchone()
    return (
        normalize_llm_agent_simulation_result(json.loads(row["result_json"]))
        if row
        else None
    )


def confidence_level(value: float | None) -> str:
    if value is None:
        return "unavailable"
    if value >= 0.7:
        return "high"
    if value >= 0.5:
        return "moderate"
    return "low"


def get_population_cell_detail(
    connection: sqlite3.Connection, cell_id: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM population_cells WHERE cell_id = ?", (cell_id,)
    ).fetchone()
    return dict(row) if row else None


def decision_context_from_run(
    run_row: sqlite3.Row, requested_agent_id: str | None = None
) -> dict[str, Any] | None:
    run_result = json.loads(run_row["run_result_json"] or "{}")
    decisions = [
        normalize_llm_decision_record(item)
        for item in run_result.get("decisions", [])
    ]
    if requested_agent_id:
        decision = next(
            (
                item
                for item in decisions
                if str(item.get("agent_id")) == requested_agent_id
            ),
            None,
        )
    else:
        decision = decisions[0] if decisions else None
    if decision is None:
        return None
    simulation_result = json.loads(run_row["simulation_result_json"] or "{}")
    return {
        **decision,
        "llm_run_id": run_row["llm_run_id"],
        "simulation_id": run_row["simulation_id"],
        "cohort_id": run_row["cohort_id"],
        "model_name": run_row["model_name"],
        "scenario": run_row["scenario"],
        "simulation_created_at": run_row["simulation_created_at"],
        "run_created_at": run_row["run_created_at"],
        "calibration": simulation_result.get("calibration", {}),
    }


def find_persona_decision_context(
    connection: sqlite3.Connection,
    persona_id: str,
    simulation_id: str | None = None,
) -> dict[str, Any] | None:
    params: list[Any] = []
    where_sql = ""
    if simulation_id:
        where_sql = "WHERE r.simulation_id = ?"
        params.append(simulation_id)
    rows = connection.execute(
        f"""
        SELECT
            r.llm_run_id,
            r.simulation_id,
            r.cohort_id,
            r.model_name,
            r.result_json AS run_result_json,
            r.created_at AS run_created_at,
            s.scenario,
            s.result_json AS simulation_result_json,
            s.created_at AS simulation_created_at
        FROM llm_agent_runs AS r
        JOIN simulation_runs AS s ON s.simulation_id = r.simulation_id
        {where_sql}
        ORDER BY r.created_at DESC
        LIMIT 100
        """,
        params,
    ).fetchall()
    for row in rows:
        context = decision_context_from_run(row, persona_id)
        if context is not None:
            return context
    return None


def list_agent_decision_history(
    connection: sqlite3.Connection,
    base_agent_id: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT
            d.decision_id,
            r.llm_run_id,
            r.simulation_id,
            r.cohort_id,
            r.model_name,
            r.result_json AS run_result_json,
            r.created_at AS run_created_at,
            s.scenario,
            s.result_json AS simulation_result_json,
            s.created_at AS simulation_created_at
        FROM llm_agent_decisions AS d
        JOIN llm_agent_runs AS r ON r.llm_run_id = d.llm_run_id
        JOIN simulation_runs AS s ON s.simulation_id = r.simulation_id
        WHERE d.agent_id = ?
        ORDER BY d.created_at DESC
        LIMIT ?
        """,
        (base_agent_id, min(max(int(limit), 1), 100)),
    ).fetchall()
    history: list[dict[str, Any]] = []
    for row in rows:
        run_result = json.loads(row["run_result_json"] or "{}")
        matched_decision = next(
            (
                item
                for item in run_result.get("decisions", [])
                if stable_id("decision", row["llm_run_id"], item.get("agent_id"))
                == row["decision_id"]
            ),
            None,
        )
        if matched_decision is None:
            continue
        context = decision_context_from_run(row, str(matched_decision.get("agent_id")))
        if context is not None:
            history.append(context)
    return history


def find_behavioral_persona(variant_key: str | None) -> dict[str, Any] | None:
    return next(
        (
            persona
            for persona in BEHAVIORAL_PERSONAS
            if persona["key"] == variant_key
        ),
        None,
    )


def subtract_numeric_deltas(
    values: dict[str, float], deltas: dict[str, float]
) -> dict[str, float]:
    return {
        key: round(max(min(float(value) - float(deltas.get(key, 0.0)), 1.0), 0.0), 3)
        for key, value in values.items()
    }


def build_agent_trait_trace(
    base_agent: dict[str, Any],
    decision_context: dict[str, Any] | None,
) -> dict[str, Any]:
    base_traits = base_agent.get("traits", {})
    lineage = base_agent.get("lineage", {})
    region_city_delta = lineage.get("combined_trait_adjustment", {}) or {}
    source_calibration = lineage.get("source_trait_calibration", {}) or {}
    source_calibration_delta = source_calibration.get("trait_delta", {}) or {}
    joint_trait_model = lineage.get("joint_trait_model", {}) or {}
    joint_trait_delta = joint_trait_model.get("joint_delta", {}) or {}
    pre_joint_traits = joint_trait_model.get("pre_joint_traits") or (
        subtract_numeric_deltas(base_traits, joint_trait_delta)
    )
    before_source_calibration = subtract_numeric_deltas(
        pre_joint_traits, source_calibration_delta
    )
    demographic_rule_traits = subtract_numeric_deltas(
        before_source_calibration, region_city_delta
    )
    persona = find_behavioral_persona(
        decision_context.get("behavioral_variant") if decision_context else None
    )
    persona_delta = persona.get("trait_deltas", {}) if persona else {}
    after_persona_traits = apply_numeric_deltas(base_traits, persona_delta)
    calibration = decision_context.get("calibration", {}) if decision_context else {}
    calibration_delta = (
        calibration.get("trait_deltas", {}) if calibration.get("is_applied") else {}
    )
    calculated_effective_traits = apply_numeric_deltas(
        after_persona_traits, calibration_delta
    )
    effective_traits = (
        decision_context.get("traits", calculated_effective_traits)
        if decision_context
        else base_traits
    )
    trait_names = sorted(
        set(base_traits)
        | set(effective_traits)
        | set(TRAIT_SOURCE_DEFINITIONS)
    )
    trace = []
    for trait_name in trait_names:
        source = TRAIT_SOURCE_DEFINITIONS.get(trait_name, {})
        confidence = base_agent.get("trait_confidence", {}).get(
            trait_name, source.get("confidence")
        )
        trace.append(
            {
                "trait_name": trait_name,
                "demographic_rule_estimate": demographic_rule_traits.get(trait_name),
                "region_city_delta": round(float(region_city_delta.get(trait_name, 0.0)), 3),
                "source_calibration_delta": round(
                    float(source_calibration_delta.get(trait_name, 0.0)), 3
                ),
                "pre_joint_value": pre_joint_traits.get(trait_name),
                "joint_trait_delta": round(
                    float(joint_trait_delta.get(trait_name, 0.0)), 3
                ),
                "base_agent_value": base_traits.get(trait_name),
                "persona_delta": round(float(persona_delta.get(trait_name, 0.0)), 3),
                "after_persona_value": after_persona_traits.get(trait_name),
                "calibration_delta": round(float(calibration_delta.get(trait_name, 0.0)), 3),
                "effective_value": effective_traits.get(trait_name),
                "confidence": confidence,
                "confidence_level": confidence_level(confidence),
                "source_type": source.get("source_type", "unknown"),
                "source_inputs": source.get("inputs", []),
                "source_note": source.get("note", ""),
            }
        )
    return {
        "demographic_rule_traits": demographic_rule_traits,
        "base_agent_traits": base_traits,
        "after_persona_traits": after_persona_traits,
        "effective_traits": effective_traits,
        "region_city_delta": region_city_delta,
        "source_calibration_delta": source_calibration_delta,
        "source_calibration": source_calibration,
        "pre_joint_traits": pre_joint_traits,
        "joint_trait_delta": joint_trait_delta,
        "joint_trait_model": joint_trait_model,
        "persona_delta": persona_delta,
        "calibration_delta": calibration_delta,
        "trace": trace,
    }


def build_agent_detail(
    connection: sqlite3.Connection,
    agent_id: str,
    simulation_id: str | None = None,
) -> dict[str, Any] | None:
    requested_agent_id = agent_id.strip()
    decision_context = None
    base_agent_id = requested_agent_id
    agent_kind = "base"
    base_row = connection.execute(
        "SELECT * FROM synthetic_agents WHERE agent_id = ?", (requested_agent_id,)
    ).fetchone()
    if base_row is None:
        decision_context = find_persona_decision_context(
            connection, requested_agent_id, simulation_id
        )
        if decision_context is None:
            return None
        base_agent_id = str(decision_context.get("source_agent_id") or "")
        base_row = connection.execute(
            "SELECT * FROM synthetic_agents WHERE agent_id = ?", (base_agent_id,)
        ).fetchone()
        if base_row is None:
            return None
        agent_kind = "persona"

    base_agent = serialize_agent(base_row)
    decision_history = list_agent_decision_history(connection, base_agent_id)
    if decision_context is None and simulation_id:
        decision_context = next(
            (
                item
                for item in decision_history
                if item.get("simulation_id") == simulation_id
            ),
            None,
        )
    trait_detail = build_agent_trait_trace(base_agent, decision_context)
    persona = find_behavioral_persona(
        decision_context.get("behavioral_variant") if decision_context else None
    )
    lineage = base_agent.get("lineage", {})
    represented_weight = (
        float(decision_context.get("represented_weight", 0.0))
        if decision_context
        else float(base_agent.get("weight", 0.0))
    )
    return {
        "requested_agent_id": requested_agent_id,
        "display_agent_id": requested_agent_id,
        "agent_kind": agent_kind,
        "base_agent_id": base_agent_id,
        "base_agent": base_agent,
        "demographics": {
            key: base_agent.get(key)
            for key in (
                "country",
                "region_level",
                "province",
                "city",
                "county",
                "year",
                "age_group",
                "gender",
                "urban_rural",
                "education_level",
                "income_band",
            )
        },
        "represented_population": {
            "base_agent_weight": float(base_agent.get("weight", 0.0)),
            "persona_weight_share": (
                decision_context.get("persona_weight_share") if decision_context else None
            ),
            "represented_weight": represented_weight,
            "meaning": (
                "This Persona carries its behavioral share of the source base Agent weight."
                if decision_context
                else "This base Agent weight is the estimated population represented by this synthetic unit."
            ),
        },
        "traits": trait_detail,
        "tags": base_agent.get("tags", []),
        "sources": base_agent.get("sources", []),
        "lineage": lineage,
        "population_cell": get_population_cell_detail(
            connection, str(base_agent.get("cell_id"))
        ),
        "adjustments": {
            "region": lineage.get("region_adjustment", {}),
            "city_tier": lineage.get("city_tier_adjustment", {}),
            "combined_region_city_delta": lineage.get(
                "combined_trait_adjustment", {}
            ),
            "source_trait_calibration": lineage.get(
                "source_trait_calibration", {}
            ),
            "joint_trait_model": lineage.get("joint_trait_model", {}),
            "persona": persona or {},
            "calibration": (
                decision_context.get("calibration", {}) if decision_context else {}
            ),
            "calculation_order": [
                "demographic_rule_estimate",
                "region_and_city_adjustments",
                "source_trait_calibration",
                "joint_trait_distribution",
                "behavioral_persona_adjustment",
                "feedback_calibration",
            ],
            "double_counting_note": (
                "Stored base traits already include region/city adjustments, source-trait calibration and the joint-trait residual. Persona and feedback deltas are applied once after the base traits."
            ),
        },
        "confidence": {
            "overall_trait_confidence": base_agent.get("confidence"),
            "overall_trait_confidence_level": confidence_level(
                base_agent.get("confidence")
            ),
            "trait_confidence": base_agent.get("trait_confidence", {}),
            "decision_confidence": (
                decision_context.get("confidence") if decision_context else None
            ),
            "decision_confidence_level": confidence_level(
                decision_context.get("confidence") if decision_context else None
            ),
            "population_data_status": "source_backed_public_census",
            "derived_fields": [
                "education_level",
                "income_band",
                "latent_traits",
                "region_adjustment",
                "city_tier_adjustment",
            ],
            "note": (
                "Population totals and geography are source-backed. Innovation, privacy and trust traits use bounded public-survey proxy calibration; education, income, price, risk, social influence and regional adjustments remain model-derived proxies."
            ),
        },
        "current_decision": decision_context,
        "decision_history": decision_history,
        "version": base_agent.get("version"),
    }


def run_cohort_simulation(
    connection: sqlite3.Connection,
    cohort_id: str,
    scenario: str,
    model_version: str = "v1_trait_rules",
    scenario_profile: dict[str, Any] | None = None,
    scenario_reference: dict[str, Any] | None = None,
    market_as_of: str | None = None,
    market_snapshot_ids: list[str] | None = None,
    use_market_data: bool = True,
    *,
    frozen_cohort: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    cohort = get_cohort(connection, cohort_id) if frozen_cohort is None else frozen_cohort
    if cohort is None:
        return None

    cohort_result = cohort["result"]
    traits = cohort_result.get("average_traits", {})
    confidence_summary = cohort_result.get("confidence_summary", {})
    distributions = cohort_result.get("distributions", {})
    total_weight = cohort_result.get("total_weight", 0.0)
    matched_agents = cohort_result.get("matched_agents", 0)
    scenario_profile = scenario_profile or analyze_scenario_text(scenario)
    scenario_reference = scenario_reference or {}
    market_context = (
        resolve_market_context(
            connection,
            scenario_profile=scenario_profile,
            cohort=cohort,
            scenario_reference=scenario_reference,
            as_of_date=market_as_of,
            snapshot_ids=market_snapshot_ids,
        )
        if use_market_data
        else {
            "market_context_id": None,
            "status": "disabled",
            "as_of_date": market_as_of,
            "snapshots": [],
            "coverage": 0.0,
            "confidence": 0.0,
            "freshness_status": "unavailable",
            "warnings": ["Market data was disabled for this simulation."],
        }
    )
    scenario_profile = apply_market_context_to_profile(
        scenario_profile, market_context
    )
    calibration_model = get_latest_calibration_version(connection, cohort_id)
    baseline_profile = build_dynamic_baseline(
        cohort_result,
        scenario_profile,
        calibration_model,
        connection=connection,
    )
    baseline_score = calculate_scenario_score(
        traits,
        scenario_profile,
        baseline_profile["value"],
    )
    calibration = build_calibration_application(
        connection,
        cohort_id,
        traits,
        scenario_profile,
        baseline_score,
        total_weight,
        baseline_profile["value"],
        calibration_model,
    )
    adjusted_traits = calibration["adjusted_traits"]
    adjusted_scenario_profile = calibration["adjusted_scenario_profile"]
    score = calculate_scenario_score(
        adjusted_traits,
        adjusted_scenario_profile,
        baseline_profile["value"],
    )
    target_stage = (
        scenario_reference.get("definition", {})
        .get("target_behavior", {})
        .get("stage")
        or adjusted_scenario_profile.get("target_behavior_stage")
    )
    behavior_journey = calculate_rule_journey(
        adjusted_traits,
        adjusted_scenario_profile,
        baseline_profile,
        total_weight,
        confidence_summary,
        target_stage=target_stage,
    )
    counterfactual_benchmark = build_counterfactual_benchmark(
        adjusted_traits,
        adjusted_scenario_profile,
        baseline_profile["value"],
    )
    segments = estimate_simulation_segments(total_weight, score)
    explanations = build_simulation_explanations(
        adjusted_traits,
        adjusted_scenario_profile,
        distributions,
    )
    explanations = add_calibration_to_explanations(explanations, calibration)
    baseline_segments = estimate_simulation_segments(total_weight, baseline_score)
    created_at = datetime.now(timezone.utc).isoformat()
    simulation_id = stable_id("sim", cohort_id, scenario, created_at)
    factor_graph = build_factor_graph(
        simulation_id,
        cohort,
        adjusted_traits,
        adjusted_scenario_profile,
        score,
        baseline_profile,
        calibration,
        model_version,
        created_at,
    )
    result = {
        "cohort_id": cohort_id,
        "cohort_name": cohort["name"],
        "scenario": scenario,
        "scenario_id": scenario_reference.get("scenario_id"),
        "scenario_version_id": scenario_reference.get("scenario_version_id"),
        "scenario_name": scenario_reference.get("scenario_name"),
        "scenario_definition": scenario_reference.get("definition"),
        "market_context_id": market_context.get("market_context_id"),
        "market_context": market_context,
        "model_version": model_version,
        "matched_agents": matched_agents,
        "total_weight": total_weight,
        "acceptance_score": score["acceptance_score"],
        "adoption_probability": score["adoption_probability"],
        "estimated_adopters": segments["estimated_adopters"],
        "estimated_resistant": segments["estimated_resistant"],
        "risk_flags": score["risk_flags"],
        "counterfactual_benchmark": counterfactual_benchmark,
        "scenario_profile": adjusted_scenario_profile,
        "baseline_profile": baseline_profile,
        "confidence_summary": confidence_summary,
        "key_drivers": explanations["key_drivers"],
        "explanation_tree": explanations["explanation_tree"],
        "factor_graph": factor_graph,
        "behavior_journey": behavior_journey,
        "calibration": {
            **calibration,
            "baseline": {
                "acceptance_score": baseline_score["acceptance_score"],
                "adoption_probability": baseline_score["adoption_probability"],
                "estimated_adopters": baseline_segments["estimated_adopters"],
                "estimated_resistant": baseline_segments["estimated_resistant"],
                "risk_flags": baseline_score["risk_flags"],
                "scenario_profile": scenario_profile,
                "average_traits": traits,
            },
            "calibrated": {
                "acceptance_score": score["acceptance_score"],
                "adoption_probability": score["adoption_probability"],
                "estimated_adopters": segments["estimated_adopters"],
                "estimated_resistant": segments["estimated_resistant"],
                "risk_flags": score["risk_flags"],
                "scenario_profile": adjusted_scenario_profile,
                "average_traits": adjusted_traits,
            },
        },
    }
    connection.execute(
        """
        INSERT INTO simulation_runs (
            simulation_id, cohort_id, scenario, scenario_id,
            scenario_version_id, market_context_id, model_version, result_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            simulation_id,
            cohort_id,
            scenario,
            scenario_reference.get("scenario_id"),
            scenario_reference.get("scenario_version_id"),
            market_context.get("market_context_id"),
            model_version,
            json.dumps(result, ensure_ascii=False),
            created_at,
        ),
    )
    save_factor_graph(connection, factor_graph)
    behavior_journey = save_behavior_journey(
        connection,
        simulation_id,
        cohort_id,
        behavior_journey,
        model_version,
    )
    result["behavior_journey"] = behavior_journey
    connection.execute(
        "UPDATE simulation_runs SET result_json = ? WHERE simulation_id = ?",
        (json.dumps(result, ensure_ascii=False), simulation_id),
    )
    connection.commit()
    return {
        "simulation_id": simulation_id,
        "created_at": created_at,
        **result,
    }


def analyze_scenario_text(scenario: str) -> dict[str, Any]:
    text = scenario.lower()
    product_category = detect_product_category(text)
    price_info = extract_price_info(text)
    trial_info = extract_trial_info(text)
    promotion_info = extract_promotion_info(text, price_info, trial_info)
    financial_info = extract_financial_market_context(
        text, product_category["category"]
    )
    privacy_intensity = keyword_intensity(
        text, ("隐私", "个人信息", "数据", "定位", "实名", "privacy", "data")
    )
    data_action_intensity = detect_data_action_intensity(text)
    privacy_intensity = max(privacy_intensity, data_action_intensity)
    price_keyword_intensity = keyword_intensity(
        text, ("价格", "付费", "月费", "订阅", "会员", "贵", "price", "paid", "$", "元")
    )
    innovation_fit = keyword_intensity(
        text, ("ai", "智能", "自动", "创新", "效率", "新产品", "agent", "automation")
    )
    trust_requirement = keyword_intensity(
        text, ("医疗", "金融", "保险", "安全", "政府", "合规", "认证", "trust")
    )
    if data_action_intensity > 0:
        trust_requirement = max(trust_requirement, round(data_action_intensity * 0.75, 3))
    social_spread = keyword_intensity(
        text, ("社交", "分享", "朋友", "社区", "口碑", "推荐", "viral", "social")
    )
    if promotion_info["regular_price_amount"] is not None:
        price_info = {
            "price_amount": promotion_info["regular_price_amount"],
            "price_period": promotion_info["regular_price_period"],
            "price_tier": promotion_info["long_term_price_tier"],
            "price_intensity": promotion_info["long_term_price_intensity"],
        }
    if price_info["price_amount"] is not None:
        price_intensity = price_info["price_intensity"]
    else:
        price_intensity = price_keyword_intensity
    return {
        "product_category": product_category["category"],
        "product_category_label": product_category["label"],
        "product_category_confidence": product_category["confidence"],
        "product_category_evidence": product_category["evidence"],
        "privacy_intensity": privacy_intensity,
        "data_action_intensity": data_action_intensity,
        "price_intensity": price_intensity,
        "price_amount": price_info["price_amount"],
        "price_period": price_info["price_period"],
        "price_tier": price_info["price_tier"],
        "trial_available": trial_info["trial_available"],
        "trial_days": trial_info["trial_days"],
        "trial_strength": trial_info["trial_strength"],
        **promotion_info,
        "innovation_fit": innovation_fit,
        "trust_requirement": trust_requirement,
        "social_spread": social_spread,
        **financial_info,
    }


def detect_product_category(text: str) -> dict[str, Any]:
    ai_terms = ("ai", "智能", "agent", "自动化", "automation")
    learning_terms = ("学习", "教育", "课程", "作业", "写作", "翻译", "考试", "education", "learning")
    productivity_terms = ("效率", "办公", "生产力", "工作流", "productivity", "workflow")
    ai_hits = [term for term in ai_terms if term in text]
    learning_hits = [term for term in learning_terms if term in text]
    productivity_hits = [term for term in productivity_terms if term in text]
    if ai_hits and learning_hits:
        prior = PRODUCT_CATEGORY_PRIORS["ai_learning"]
        evidence = [*ai_hits, *learning_hits][:6]
        return {
            "category": "ai_learning",
            "label": prior["label"],
            "confidence": round(min(0.5 + len(evidence) * 0.08, 0.85), 3),
            "evidence": evidence,
        }
    if ai_hits and productivity_hits:
        prior = PRODUCT_CATEGORY_PRIORS["ai_productivity"]
        evidence = [*ai_hits, *productivity_hits][:6]
        return {
            "category": "ai_productivity",
            "label": prior["label"],
            "confidence": round(min(0.5 + len(evidence) * 0.08, 0.85), 3),
            "evidence": evidence,
        }
    category_keywords = {
        "financial_service": ("金融", "银行", "理财", "贷款", "保险", "支付", "finance", "bank"),
        "health_service": ("医疗", "健康", "问诊", "诊断", "药品", "health", "medical"),
        "ai_learning": ("学习", "教育", "课程", "作业", "写作", "翻译", "考试", "education", "learning"),
        "ai_productivity": ("ai", "智能", "效率", "办公", "自动化", "agent", "productivity", "automation"),
        "ecommerce": ("电商", "购物", "商品", "零售", "下单", "商城", "ecommerce", "shopping"),
        "social_community": ("社交", "社区", "朋友", "分享", "内容创作", "social", "community"),
        "consumer_subscription": ("会员", "订阅", "月费", "年费", "付费内容", "subscription", "membership"),
    }
    scored = []
    for category, keywords in category_keywords.items():
        hits = [keyword for keyword in keywords if keyword in text]
        scored.append((len(hits), category, hits))
    hit_count, category, evidence = max(scored, key=lambda item: item[0])
    if hit_count <= 0:
        category = "generic"
        evidence = []
    prior = PRODUCT_CATEGORY_PRIORS[category]
    classification_confidence = min(0.35 + hit_count * 0.15, 0.8) if hit_count else 0.2
    return {
        "category": category,
        "label": prior["label"],
        "confidence": round(classification_confidence, 3),
        "evidence": evidence[:6],
    }


def weighted_distribution_adjustment(
    distribution: list[dict[str, Any]],
    adjustments: dict[str, float],
) -> float:
    return sum(
        float(item.get("share", 0.0)) * adjustments.get(str(item.get("value")), 0.0)
        for item in distribution
    )


def build_dynamic_baseline(
    cohort_result: dict[str, Any],
    scenario_profile: dict[str, Any],
    calibration_model: dict[str, Any] | None = None,
    connection: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    category = scenario_profile.get("product_category", "generic")
    product_prior = PRODUCT_CATEGORY_PRIORS.get(category, PRODUCT_CATEGORY_PRIORS["generic"])
    global_model = None
    category_model = None
    stage_models: dict[str, dict[str, Any]] = {}
    if connection is not None:
        global_model = resolve_baseline_model(
            connection,
            product_category="__global__",
            behavior_stage="adoption",
        )
        category_model = resolve_baseline_model(
            connection,
            product_category=category,
            behavior_stage="adoption",
        )
        for stage in (
            "awareness",
            "consideration",
            "trial",
            "purchase",
            "renewal",
            "retention",
        ):
            stage_models[stage] = resolve_baseline_model(
                connection,
                product_category=category,
                behavior_stage=stage,
            )
    global_value = float(
        global_model["posterior_value"]
        if global_model is not None
        else GLOBAL_BASELINE_PRIOR["value"]
    )
    category_value = float(
        category_model["posterior_value"]
        if category_model is not None
        else product_prior["value"]
    )
    category_confidence = float(
        category_model["confidence"]
        if category_model is not None
        else product_prior["confidence"]
    )
    distributions = cohort_result.get("distributions", {})
    age_adjustment = weighted_distribution_adjustment(
        distributions.get("age_group", []), AGE_BASELINE_ADJUSTMENTS
    )
    education_adjustment = weighted_distribution_adjustment(
        distributions.get("education_level", []), EDUCATION_BASELINE_ADJUSTMENTS
    )
    urban_adjustment = weighted_distribution_adjustment(
        distributions.get("urban_rural", []), URBAN_BASELINE_ADJUSTMENTS
    )
    income_adjustment = 0.0
    if scenario_profile.get("price_intensity", 0.0) > 0:
        income_adjustment = weighted_distribution_adjustment(
            distributions.get("income_band", []), INCOME_BASELINE_ADJUSTMENTS
        )
    target_adjustment = round(
        max(min(age_adjustment + education_adjustment + income_adjustment + urban_adjustment, 0.08), -0.08),
        4,
    )
    model = calibration_model or {}
    history_adjustment = round(
        float(model.get("behavior_delta", {}).get("adoption_probability_bias", 0.0) or 0.0),
        4,
    )
    value = round(clamp(category_value + target_adjustment + history_adjustment), 4)
    cohort_confidence = float(cohort_result.get("confidence_summary", {}).get("overall", 0.0) or 0.0)
    components = [
        {
            "component": "global_prior",
            "value": global_value,
            "adjustment": global_value,
            "source": (
                global_model["baseline_model_id"]
                if global_model is not None
                else GLOBAL_BASELINE_PRIOR["source"]
            ),
            "confidence": (
                global_model["confidence"]
                if global_model is not None
                else GLOBAL_BASELINE_PRIOR["confidence"]
            ),
            "validation_status": (
                global_model["validation_status"]
                if global_model is not None
                else "unvalidated"
            ),
            "note": (
                f"{global_model['source_name']}; "
                f"n={global_model['observed_trials']:.0f}."
                if global_model is not None
                else GLOBAL_BASELINE_PRIOR["note"]
            ),
        },
        {
            "component": "product_category",
            "value": category_value,
            "adjustment": round(category_value - global_value, 4),
            "source": (
                category_model["baseline_model_id"]
                if category_model is not None
                else "mvp_product_category_prior"
            ),
            "confidence": category_confidence,
            "validation_status": (
                category_model["validation_status"]
                if category_model is not None
                else "unvalidated"
            ),
            "note": (
                f"Category={category}; source={category_model['source_name']}; "
                f"observed n={category_model['observed_trials']:.0f}; "
                f"evidence records={category_model['evidence_count']}."
                if category_model is not None
                else f"Category={category}; deterministic category prior pending real adoption-data calibration."
            ),
        },
        {
            "component": "target_population",
            "value": target_adjustment,
            "adjustment": target_adjustment,
            "source": "cohort_demographic_distribution",
            "confidence": round(cohort_confidence * 0.8, 3),
            "note": "Weighted adjustment from age, education, paid-scenario income, and urban/rural distributions.",
        },
    ]
    if model.get("feedback_count", 0):
        components.append(
            {
                "component": "historical_feedback",
                "value": history_adjustment,
                "adjustment": history_adjustment,
                "source": model.get("calibration_version_id"),
                "confidence": float(model.get("confidence", 0.0)),
                "note": f"Bounded bias from {model.get('feedback_count', 0)} cohort feedback records.",
            }
        )
    confidence_weights = {"global_prior": 0.15, "product_category": 0.50, "target_population": 0.35, "historical_feedback": 0.35}
    weighted_confidence = sum(
        component["confidence"] * confidence_weights[component["component"]]
        for component in components
    )
    weight_total = sum(confidence_weights[component["component"]] for component in components)
    return {
        "value": value,
        "confidence": round(weighted_confidence / weight_total, 3) if weight_total else 0.0,
        "product_category": category,
        "product_category_label": product_prior["label"],
        "category_prior_value": round(category_value, 4),
        "target_population_adjustment": target_adjustment,
        "historical_feedback_adjustment": history_adjustment,
        "feedback_count": int(model.get("feedback_count", 0) or 0),
        "calibration_version_id": model.get("calibration_version_id"),
        "components": components,
        "version": "dynamic_baseline_v2",
        "baseline_model_version": BASELINE_MODEL_VERSION,
        "baseline_model_id": (
            category_model.get("baseline_model_id") if category_model else None
        ),
        "source": (
            category_model.get("source_name")
            if category_model
            else "legacy_mvp_prior"
        ),
        "source_type": (
            category_model.get("source_type") if category_model else "mvp_prior"
        ),
        "validation_status": (
            category_model.get("validation_status")
            if category_model
            else "unvalidated"
        ),
        "observed_trials": (
            float(category_model.get("observed_trials", 0.0))
            if category_model
            else 0.0
        ),
        "effective_sample_size": (
            float(category_model.get("effective_sample_size", 0.0))
            if category_model
            else 0.0
        ),
        "evidence_count": (
            int(category_model.get("evidence_count", 0))
            if category_model
            else 0
        ),
        "fallback_used": (
            bool(category_model.get("fallback_used")) if category_model else False
        ),
        "stage_models": stage_models,
        "note": (
            "Versioned hierarchical baseline. MVP priors remain explicitly "
            "unvalidated until observations with successes and trials are recorded."
        ),
    }


def build_calibration_application(
    connection: sqlite3.Connection,
    cohort_id: str,
    traits: dict[str, float],
    scenario_profile: dict[str, Any],
    baseline_score: dict[str, Any],
    total_weight: float,
    baseline_value: float,
    calibration_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model = calibration_model
    if model is None:
        model = get_latest_calibration_version(connection, cohort_id)
    if model is None:
        return {
            "is_applied": False,
            "model": empty_calibration_model(cohort_id),
            "trait_deltas": {},
            "scenario_deltas": {},
            "behavior_delta": {},
            "behavior_delta_applied_to_baseline": False,
            "confidence_delta": {},
            "adjusted_traits": dict(traits),
            "adjusted_scenario_profile": dict(scenario_profile),
            "adoption_probability_delta": 0.0,
            "estimated_adopters_delta": 0.0,
        }

    trait_deltas = model.get("trait_delta", {})
    scenario_deltas = model.get("scenario_delta", {})
    behavior_delta = model.get("behavior_delta", {})
    adjusted_traits = apply_numeric_deltas(traits, trait_deltas)
    adjusted_scenario_profile = apply_numeric_deltas(scenario_profile, scenario_deltas)
    adjusted_score = calculate_scenario_score(
        adjusted_traits,
        adjusted_scenario_profile,
        baseline_value,
    )
    adoption_probability_delta = round(
        adjusted_score["adoption_probability"] - baseline_score["adoption_probability"],
        4,
    )
    estimated_adopters_delta = round(total_weight * adoption_probability_delta, 1)
    return {
        "is_applied": True,
        "model": model,
        "trait_deltas": trait_deltas,
        "scenario_deltas": scenario_deltas,
        "behavior_delta": behavior_delta,
        "behavior_delta_applied_to_baseline": True,
        "confidence_delta": model.get("confidence_delta", {}),
        "adjusted_traits": adjusted_traits,
        "adjusted_scenario_profile": adjusted_scenario_profile,
        "adoption_probability_delta": adoption_probability_delta,
        "estimated_adopters_delta": estimated_adopters_delta,
    }


def empty_calibration_model(cohort_id: str) -> dict[str, Any]:
    return {
        "calibration_version_id": None,
        "cohort_id": cohort_id,
        "source_feedback_ids": [],
        "feedback_count": 0,
        "average_prediction_error": 0.0,
        "trait_delta": {},
        "scenario_delta": {},
        "behavior_delta": {},
        "confidence_delta": {},
        "confidence": 0.0,
        "note": "No prior feedback for this cohort.",
        "created_at": None,
    }


def apply_numeric_deltas(
    values: dict[str, Any],
    deltas: dict[str, float],
) -> dict[str, Any]:
    adjusted = dict(values)
    for key, delta in deltas.items():
        current = adjusted.get(key)
        if isinstance(current, (int, float)):
            adjusted[key] = round(clamp(float(current) + float(delta)), 3)
    return adjusted


def apply_behavior_delta_to_score(
    score: dict[str, Any],
    behavior_delta: dict[str, float],
) -> dict[str, Any]:
    bias = float(behavior_delta.get("adoption_probability_bias", 0.0) or 0.0)
    if not bias:
        return score
    acceptance_score = round(clamp(score["acceptance_score"] + bias), 3)
    return {
        **score,
        "acceptance_score": acceptance_score,
        "adoption_probability": acceptance_score,
    }


def add_calibration_to_explanations(
    explanations: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    if not calibration.get("is_applied"):
        return explanations
    model = calibration.get("model", {})
    child = {
        "factor": "calibration_feedback",
        "evidence": [
            f"version={model.get('calibration_version_id')}",
            f"feedback_count={model.get('feedback_count', 0)}",
            f"average_prediction_error={model.get('average_prediction_error', 0.0)}",
            f"adoption_probability_delta={calibration.get('adoption_probability_delta', 0.0)}",
        ],
    }
    tree = dict(explanations.get("explanation_tree", {}))
    tree["children"] = [*tree.get("children", []), child]
    key_drivers = list(explanations.get("key_drivers", []))
    delta = calibration.get("adoption_probability_delta", 0.0)
    if delta > 0:
        key_drivers.append("历史真实反馈使本次 cohort 的校准后接受度上调。")
    elif delta < 0:
        key_drivers.append("历史真实反馈使本次 cohort 的校准后接受度下调。")
    else:
        key_drivers.append("历史真实反馈已应用，但对本次场景的净影响接近 0。")
    return {"key_drivers": key_drivers, "explanation_tree": tree}


def extract_price_info(text: str) -> dict[str, Any]:
    amount = extract_price_amount(text)
    free_trial_mentioned = any(
        term in text for term in ("免费试用", "免费体验", "free trial")
    )
    explicit_free_product = (
        ("免费" in text or "free" in text)
        and not free_trial_mentioned
        and not re.search(r"(?:不|并非|不是|no|not)\s*(?:是|为)?\s*(?:免费|free)", text)
    )
    if amount is None and explicit_free_product:
        return {
            "price_amount": 0.0,
            "price_period": "unknown",
            "price_tier": "free",
            "price_intensity": 0.0,
        }

    if amount is None:
        return {
            "price_amount": None,
            "price_period": "unknown",
            "price_tier": "unknown",
            "price_intensity": 0.0,
        }

    period = detect_price_period(text)
    monthly_amount = normalize_to_monthly_price(amount, period)
    tier, intensity = price_amount_to_intensity(monthly_amount)
    return {
        "price_amount": amount,
        "price_period": period,
        "price_tier": tier,
        "price_intensity": intensity,
    }


def extract_price_amount(text: str) -> float | None:
    patterns = [
        r"(?:月费|每月|月付|订阅|会员|价格|售价|付费)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块|rmb|¥|￥)?",
        r"(?:¥|￥|rmb|\$)\s*([0-9]+(?:\.[0-9]+)?)",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:元|块)\s*(?:/月|每月|一个月|月)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return float(match.group(1))
    return None


def detect_price_period(text: str) -> str:
    if any(keyword in text for keyword in ("年费", "每年", "/年", "一年", "年付")):
        return "yearly"
    if any(keyword in text for keyword in ("日费", "每天", "/天", "一天")):
        return "daily"
    if any(keyword in text for keyword in ("月费", "每月", "/月", "一个月", "月付", "订阅", "会员")):
        return "monthly"
    return "one_time"


def normalize_to_monthly_price(amount: float, period: str) -> float:
    if period == "yearly":
        return amount / 12.0
    if period == "daily":
        return amount * 30.0
    return amount


def price_amount_to_intensity(monthly_amount: float) -> tuple[str, float]:
    if monthly_amount <= 0:
        return "free", 0.0
    if monthly_amount < 20:
        return "low", 0.2
    if monthly_amount < 50:
        return "medium", 0.45
    if monthly_amount < 100:
        return "high", 0.7
    return "very_high", 0.9


def keyword_intensity(text: str, keywords: tuple[str, ...]) -> float:
    hits = sum(1 for keyword in keywords if keyword in text)
    return min(hits / 3.0, 1.0)


def detect_data_action_intensity(text: str) -> float:
    action_terms = (
        "上传", "提交", "授权", "读取", "访问", "保存", "同步", "导入", "扫描",
        "upload", "submit", "authorize", "access", "store", "sync", "import",
    )
    content_terms = (
        "资料", "文件", "文档", "照片", "通讯录", "学习记录", "聊天记录", "位置",
        "交易记录", "支付记录", "账户", "银行卡", "账单", "流水", "金融数据",
        "个人信息", "数据", "material", "file", "document", "photo", "record", "account", "transaction", "location",
    )
    action_hits = sum(1 for term in action_terms if term in text)
    content_hits = sum(1 for term in content_terms if term in text)
    if action_hits and content_hits:
        return min(0.55 + 0.1 * (action_hits - 1) + 0.08 * (content_hits - 1), 1.0)
    return 0.0


def extract_trial_info(text: str) -> dict[str, Any]:
    trial_terms = ("免费试用", "免费体验", "试用期", "free trial", "trial period")
    trial_available = any(term in text for term in trial_terms)
    trial_negated = any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in (
            r"(?:不|无|没有|未)\s*(?:提供|包含|支持)?\s*(?:免费试用|免费体验|试用期)",
            r"(?:免费试用|免费体验|试用期)\s*(?:不可用|不提供|没有)",
            r"(?:no|without|does not|doesn't)\s+[^,.，。]{0,18}(?:free trial|trial period)",
        )
    )
    if trial_negated:
        return {"trial_available": False, "trial_days": None, "trial_strength": 0.0}
    if not trial_available:
        return {"trial_available": False, "trial_days": None, "trial_strength": 0.0}
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:天|日|day|days)", text)
    trial_days = float(match.group(1)) if match else None
    if trial_days is None:
        trial_strength = 0.5
    else:
        trial_strength = min(max(trial_days / 14.0, 0.25), 1.0)
    return {
        "trial_available": True,
        "trial_days": trial_days,
        "trial_strength": round(trial_strength, 3),
    }


def extract_promotion_info(
    text: str,
    price_info: dict[str, Any],
    trial_info: dict[str, Any],
) -> dict[str, Any]:
    promotion_types: list[str] = []
    if trial_info.get("trial_available"):
        promotion_types.append("free_trial")

    introductory_price = extract_introductory_price(text)
    regular_price = extract_regular_price(text)
    discount_rate = extract_discount_rate(text)
    discount_amount = extract_labeled_amount(text, ("立减", "满减", "优惠券"))
    cashback_amount = extract_labeled_amount(text, ("返现", "返还"))
    refund_days = extract_refund_guarantee_days(text)
    duration_months = extract_promotion_duration_months(text)

    if introductory_price is not None:
        promotion_types.append("introductory_price")
    if discount_rate is not None:
        promotion_types.append("percentage_discount")
    if "优惠券" in text:
        promotion_types.append("coupon")
    elif discount_amount is not None:
        promotion_types.append("instant_discount")
    if cashback_amount is not None:
        promotion_types.append("cashback")
    if any(term in text for term in ("买一赠一", "买一个月赠一个月", "赠送一个月", "赠1个月")):
        promotion_types.append("bonus_period")
    if refund_days is not None or any(term in text for term in ("退款保障", "无理由退款", "可退款")):
        promotion_types.append("refund_guarantee")
    if any(term in text for term in ("年付优惠", "年费优惠", "年付更优惠")):
        promotion_types.append("annual_discount")
    if "限时" in text:
        promotion_types.append("limited_time")

    regular_amount = regular_price["amount"] if regular_price else price_info.get("price_amount")
    regular_period = regular_price["period"] if regular_price else price_info.get("price_period", "unknown")
    regular_monthly = (
        normalize_to_monthly_price(float(regular_amount), regular_period)
        if regular_amount is not None
        else None
    )

    introductory_amount = introductory_price["amount"] if introductory_price else None
    introductory_period = introductory_price["period"] if introductory_price else regular_period
    introductory_monthly = (
        normalize_to_monthly_price(float(introductory_amount), introductory_period)
        if introductory_amount is not None
        else None
    )
    if introductory_monthly is None and discount_rate is not None and regular_monthly is not None:
        introductory_monthly = regular_monthly * (1.0 - discount_rate)
        introductory_amount = round(introductory_monthly, 2)
        introductory_period = "monthly"

    if duration_months is None and introductory_monthly is not None:
        duration_months = 1.0

    effective_first_year_monthly = regular_monthly
    if regular_monthly is not None and introductory_monthly is not None:
        promoted_months = min(max(float(duration_months or 1.0), 0.0), 12.0)
        effective_first_year_monthly = (
            introductory_monthly * promoted_months
            + regular_monthly * (12.0 - promoted_months)
        ) / 12.0

    strength_candidates = [float(trial_info.get("trial_strength", 0.0) or 0.0)]
    if regular_monthly and introductory_monthly is not None:
        relative_discount = clamp((regular_monthly - introductory_monthly) / regular_monthly)
        duration_factor = min(max(float(duration_months or 1.0) / 3.0, 0.5), 1.0)
        strength_candidates.append(relative_discount * duration_factor)
    if discount_rate is not None:
        strength_candidates.append(discount_rate)
    if discount_amount is not None and regular_monthly:
        strength_candidates.append(clamp(discount_amount / regular_monthly))
    if cashback_amount is not None and regular_monthly:
        strength_candidates.append(clamp(cashback_amount / regular_monthly))
    if "bonus_period" in promotion_types:
        strength_candidates.append(0.5)
    if "refund_guarantee" in promotion_types:
        strength_candidates.append(0.25)
    promotion_strength = round(max(strength_candidates), 3)

    if regular_monthly is not None:
        long_term_tier, long_term_intensity = price_amount_to_intensity(regular_monthly)
    else:
        long_term_tier, long_term_intensity = "unknown", 0.0
    if introductory_monthly is not None:
        initial_tier, initial_intensity = price_amount_to_intensity(introductory_monthly)
    else:
        initial_tier, initial_intensity = long_term_tier, long_term_intensity

    return {
        "promotion_types": list(dict.fromkeys(promotion_types)),
        "promotion_strength": promotion_strength,
        "promotion_duration_months": duration_months,
        "introductory_price_amount": introductory_amount,
        "introductory_price_period": introductory_period if introductory_amount is not None else None,
        "initial_price_tier": initial_tier,
        "initial_price_intensity": round(initial_intensity, 3),
        "regular_price_amount": regular_amount,
        "regular_price_period": regular_period,
        "regular_monthly_price": round(regular_monthly, 2) if regular_monthly is not None else None,
        "long_term_price_tier": long_term_tier,
        "long_term_price_intensity": round(long_term_intensity, 3),
        "effective_first_year_monthly_price": (
            round(effective_first_year_monthly, 2)
            if effective_first_year_monthly is not None
            else None
        ),
        "discount_rate": round(discount_rate, 3) if discount_rate is not None else None,
        "discount_amount": discount_amount,
        "cashback_amount": cashback_amount,
        "refund_guarantee_days": refund_days,
    }


def extract_introductory_price(text: str) -> dict[str, Any] | None:
    patterns = (
        (r"(?:首月|第一个月)\s*(?:仅需|只需|价格(?:为)?|月费)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块)", "monthly"),
        (r"(?:前|首)\s*[0-9]+\s*个?月\s*(?:每月|月费|仅需|只需|价格(?:为)?)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块)", "monthly"),
        (r"(?:首年|第一年)\s*(?:仅需|只需|价格(?:为)?|年费)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块)", "yearly"),
    )
    for pattern, period in patterns:
        match = re.search(pattern, text)
        if match:
            return {"amount": float(match.group(1)), "period": period}
    return None


def extract_regular_price(text: str) -> dict[str, Any] | None:
    patterns = (
        (r"(?:正常月费|原价|恢复为|之后(?:恢复为)?|优惠结束后|次月起)\s*(?:每月|月费)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块)(?:/月|每月)?", "monthly"),
        (r"(?:正常年费|年付原价|之后(?:恢复为)?每年)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块)(?:/年|每年)?", "yearly"),
    )
    for pattern, period in patterns:
        match = re.search(pattern, text)
        if match:
            return {"amount": float(match.group(1)), "period": period}
    return None


def extract_promotion_duration_months(text: str) -> float | None:
    month_match = re.search(
        r"(?:前|首)\s*([0-9]+(?:\.[0-9]+)?|[一二三四五六七八九十]+)\s*个?月",
        text,
    )
    if month_match:
        raw_value = month_match.group(1)
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", raw_value):
            return float(raw_value)
        return float(parse_small_chinese_number(raw_value))
    if any(term in text for term in ("首月", "第一个月", "次月起")):
        return 1.0
    if any(term in text for term in ("首年", "第一年")):
        return 12.0
    return None


def parse_small_chinese_number(value: str) -> int:
    digits = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if value == "十":
        return 10
    if "十" in value:
        left, _, right = value.partition("十")
        tens = digits.get(left, 1)
        ones = digits.get(right, 0)
        return tens * 10 + ones
    return digits.get(value, 1)


def extract_discount_rate(text: str) -> float | None:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*折", text)
    if match:
        multiplier = float(match.group(1)) / 10.0
        return clamp(1.0 - multiplier)
    chinese_match = re.search(r"([一二三四五六七八九])([一二三四五六七八九])?折", text)
    if not chinese_match:
        return None
    digits = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    first = digits[chinese_match.group(1)]
    second = digits.get(chinese_match.group(2), 0)
    multiplier = (first * 10 + second) / 100.0 if chinese_match.group(2) else first / 10.0
    return clamp(1.0 - multiplier)


def extract_labeled_amount(text: str, labels: tuple[str, ...]) -> float | None:
    label_pattern = "|".join(re.escape(label) for label in labels)
    match = re.search(
        rf"(?:{label_pattern})\s*([0-9]+(?:\.[0-9]+)?)\s*(?:元|块)", text
    )
    return float(match.group(1)) if match else None


def extract_refund_guarantee_days(text: str) -> float | None:
    match = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:天|日)(?:内)?(?:无理由)?(?:可)?退款",
        text,
    )
    return float(match.group(1)) if match else None


def extract_financial_market_context(text: str, product_category: str) -> dict[str, Any]:
    finance_terms = ("金融", "银行", "理财", "贷款", "借款", "保险", "支付", "基金", "股票", "债券", "存款")
    active = product_category == "financial_service" or any(term in text for term in finance_terms)
    product_type = detect_financial_product_type(text) if active else "not_financial"
    expected_return = extract_percentage_metric(
        text, ("预期年化收益率", "年化收益率", "预期收益率", "年化收益", "预期收益")
    )
    borrowing_rate = extract_percentage_metric(
        text, ("贷款年利率", "借款年利率", "贷款利率", "借款利率", "年利率")
    )
    inflation_rate = extract_percentage_metric(text, ("通胀率", "通货膨胀率", "inflation"))

    principal_protection: bool | None = None
    if any(term in text for term in ("非保本", "不保本", "本金可能亏损", "本金不保障")):
        principal_protection = False
    elif any(term in text for term in ("保本", "本金保障", "存款保险")):
        principal_protection = True

    if any(term in text for term in ("高风险", "高波动", "剧烈波动", "可能大幅亏损", "熊市")):
        market_risk = 0.85
    elif any(term in text for term in ("中高风险", "较高风险", "市场风险", "信用风险", "波动")):
        market_risk = 0.6
    elif any(term in text for term in ("低风险", "低波动", "稳健", "保守型")):
        market_risk = 0.25
    else:
        market_risk = 0.0
    if principal_protection is False:
        market_risk = max(market_risk, 0.55)

    if any(term in text for term in ("锁定期", "封闭期", "不可提前赎回", "流动性低", "提现限制")):
        liquidity_constraint = 0.8
    elif any(term in text for term in ("赎回限制", "到期赎回", "定期持有")):
        liquidity_constraint = 0.55
    elif any(term in text for term in ("随时赎回", "灵活取用", "高流动性", "t+0")):
        liquidity_constraint = 0.1
    else:
        liquidity_constraint = 0.0

    leverage_match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*倍杠杆", text)
    if any(term in text for term in ("无杠杆", "不使用杠杆")):
        leverage_intensity = 0.0
    elif leverage_match:
        leverage_intensity = clamp((float(leverage_match.group(1)) - 1.0) / 4.0)
    elif "杠杆" in text:
        leverage_intensity = 0.6
    else:
        leverage_intensity = 0.0

    assurance_terms = ("持牌", "监管", "银行托管", "存款保险", "合规", "审计", "牌照", "资金托管")
    assurance_hits = [term for term in assurance_terms if term in text]
    regulatory_assurance = min(len(assurance_hits) / 3.0, 1.0)
    financial_assurance = regulatory_assurance
    if principal_protection is True:
        financial_assurance = min(financial_assurance + 0.35, 1.0)

    market_cycle = "unknown"
    cycle_terms = (
        ("bear", ("熊市", "市场下跌", "衰退")),
        ("bull", ("牛市", "市场上涨", "扩张")),
        ("volatile", ("震荡", "高波动", "剧烈波动")),
        ("stable", ("市场稳定", "低波动")),
    )
    for cycle, terms in cycle_terms:
        if any(term in text for term in terms):
            market_cycle = cycle
            break

    evidence = []
    for value in (
        product_type if product_type not in {"not_financial", "generic_finance"} else None,
        "expected_return" if expected_return is not None else None,
        "borrowing_rate" if borrowing_rate is not None else None,
        "inflation" if inflation_rate is not None else None,
        "principal_protection" if principal_protection is not None else None,
        "market_risk" if market_risk > 0 else None,
        "liquidity" if liquidity_constraint > 0 else None,
        "leverage" if leverage_intensity > 0 else None,
        *assurance_hits,
    ):
        if value:
            evidence.append(value)
    confidence = 0.0 if not active else min(0.25 + len(evidence) * 0.08, 0.85)
    management_terms = (
        "财务管理", "记账", "预算", "消费记录", "账单分析",
        "异常支出", "支出分析", "储蓄建议", "财务助手",
    )
    explicit_product_terms = (
        "理财产品", "投资产品", "基金", "股票", "债券",
        "贷款产品", "借款产品", "信贷产品", "保险产品",
        "保单", "存款产品", "储蓄账户", "定期存款", "存款利率",
    )
    has_structured_financial_terms = any(
        value is not None
        for value in (expected_return, borrowing_rate, principal_protection)
    ) or any(
        value > 0
        for value in (
            market_risk,
            liquidity_constraint,
            leverage_intensity,
            financial_assurance,
        )
    )
    if not active:
        context_scope = "not_financial"
    elif (
        any(term in text for term in management_terms)
        and not any(term in text for term in explicit_product_terms)
        and not has_structured_financial_terms
    ):
        context_scope = "financial_management_tool"
        product_type = "financial_management"
    elif product_type == "payment":
        context_scope = "payment_service"
    elif product_type in {"investment", "loan", "savings", "insurance"}:
        context_scope = "financial_product"
    else:
        context_scope = "general_financial_service"
    return {
        "financial_context_active": active,
        "financial_product_type": product_type,
        "financial_context_scope": context_scope,
        "expected_annual_return_pct": expected_return,
        "borrowing_annual_rate_pct": borrowing_rate,
        "inflation_rate_pct": inflation_rate,
        "principal_protection": principal_protection,
        "financial_market_risk": round(market_risk, 3),
        "liquidity_constraint": round(liquidity_constraint, 3),
        "leverage_intensity": round(leverage_intensity, 3),
        "regulatory_assurance": round(regulatory_assurance, 3),
        "financial_assurance": round(financial_assurance, 3),
        "market_cycle": market_cycle,
        "financial_context_confidence": round(confidence, 3),
        "financial_context_evidence": evidence[:10],
    }


def detect_financial_product_type(text: str) -> str:
    management_terms = (
        "财务管理", "记账", "预算", "消费记录", "账单分析",
        "异常支出", "支出分析", "储蓄建议", "财务助手",
    )
    explicit_product_terms = (
        "理财产品", "投资产品", "基金", "股票", "债券",
        "贷款产品", "借款产品", "信贷产品", "保险产品",
        "保单", "存款产品", "储蓄账户", "定期存款", "存款利率",
    )
    if (
        any(term in text for term in management_terms)
        and not any(term in text for term in explicit_product_terms)
    ):
        return "financial_management"
    categories = (
        ("loan", ("贷款", "借款", "信贷", "分期")),
        ("investment", ("理财", "基金", "股票", "债券", "投资")),
        ("savings", ("存款", "储蓄", "定期存款")),
        ("insurance", ("保险", "保单", "保障")),
        ("payment", ("支付", "钱包", "收款")),
    )
    scored = [
        (sum(1 for term in terms if term in text), product_type)
        for product_type, terms in categories
    ]
    hits, product_type = max(scored)
    return product_type if hits else "generic_finance"


def extract_percentage_metric(text: str, labels: tuple[str, ...]) -> float | None:
    label_pattern = "|".join(re.escape(label) for label in labels)
    match = re.search(
        rf"(?:{label_pattern})\s*(?:约|为|是|:|：)?\s*([0-9]+(?:\.[0-9]+)?)\s*%",
        text,
    )
    return float(match.group(1)) if match else None


def calculate_scenario_score(
    traits: dict[str, float],
    scenario_profile: dict[str, float],
    baseline_value: float | None = None,
) -> dict[str, Any]:
    innovation = traits.get("innovation_adoption", 0.5)
    price_sensitivity = traits.get("price_sensitivity", 0.5)
    privacy_concern = traits.get("privacy_concern", 0.5)
    risk_aversion = traits.get("risk_aversion", 0.5)
    trust_need = traits.get("trust_need", 0.5)
    social_influence = traits.get("social_influence", 0.5)
    trial_strength = float(scenario_profile.get("trial_strength", 0.0) or 0.0)
    promotion_strength = max(
        trial_strength,
        float(scenario_profile.get("promotion_strength", 0.0) or 0.0),
    )
    promotion_contribution = (
        0.10 * promotion_strength * (0.5 + 0.5 * price_sensitivity)
    )
    financial_active = bool(scenario_profile.get("financial_context_active"))
    financial_assurance = (
        float(scenario_profile.get("financial_assurance", 0.0) or 0.0)
        if financial_active
        else 0.0
    )
    financial_market_risk = (
        float(scenario_profile.get("financial_market_risk", 0.0) or 0.0)
        if financial_active
        else 0.0
    )
    liquidity_constraint = (
        float(scenario_profile.get("liquidity_constraint", 0.0) or 0.0)
        if financial_active
        else 0.0
    )
    leverage_intensity = (
        float(scenario_profile.get("leverage_intensity", 0.0) or 0.0)
        if financial_active
        else 0.0
    )
    financial_assurance_contribution = (
        0.08
        * financial_assurance
        * (0.5 * risk_aversion + 0.5 * trust_need)
    )
    competition_pressure = float(
        scenario_profile.get("market_competition_pressure", 0.0) or 0.0
    )
    economic_pressure = float(
        scenario_profile.get("economic_pressure", 0.0) or 0.0
    )
    economic_tailwind = float(
        scenario_profile.get("economic_tailwind", 0.0) or 0.0
    )
    market_tailwind_contribution = 0.025 * economic_tailwind * innovation
    market_data_active = bool(scenario_profile.get("market_data_active"))
    macro_demand_signal = float(
        scenario_profile.get("macro_demand_signal", 0.5) or 0.5
    )
    inflation_pressure = float(
        scenario_profile.get("inflation_pressure", 0.0) or 0.0
    )
    labor_market_pressure = float(
        scenario_profile.get("labor_market_pressure", 0.0) or 0.0
    )
    macro_demand_contribution = (
        0.08 * (macro_demand_signal - 0.5) if market_data_active else 0.0
    )
    inflation_contribution = (
        0.045 * inflation_pressure * price_sensitivity if market_data_active else 0.0
    )
    labor_market_contribution = (
        0.035 * labor_market_pressure * price_sensitivity
        if market_data_active
        else 0.0
    )

    positive = (
        0.28 * innovation
        + 0.12 * social_influence * scenario_profile["social_spread"]
        + 0.18 * scenario_profile["innovation_fit"]
        + promotion_contribution
        + financial_assurance_contribution
        + market_tailwind_contribution
        + max(macro_demand_contribution, 0.0)
    )
    negative = (
        0.18 * price_sensitivity * scenario_profile["price_intensity"]
        + 0.20 * privacy_concern * scenario_profile["privacy_intensity"]
        + 0.12 * risk_aversion
        + 0.10 * trust_need * scenario_profile["trust_requirement"]
        + 0.12 * risk_aversion * financial_market_risk
        + 0.08 * risk_aversion * liquidity_constraint
        + 0.07 * risk_aversion * leverage_intensity
        + 0.035 * competition_pressure
        + 0.055 * economic_pressure * price_sensitivity
        + max(-macro_demand_contribution, 0.0)
        + inflation_contribution
        + labor_market_contribution
    )
    dynamic_baseline = (
        GLOBAL_BASELINE_PRIOR["value"] if baseline_value is None else clamp(float(baseline_value))
    )
    acceptance_score = clamp(dynamic_baseline + positive - negative)
    adoption_probability = round(acceptance_score, 3)
    risk_flags = []
    if privacy_concern * scenario_profile["privacy_intensity"] >= 0.35:
        risk_flags.append("privacy_resistance")
    if price_sensitivity * scenario_profile["price_intensity"] >= 0.35:
        risk_flags.append("price_resistance")
    elif scenario_profile.get("price_tier") in {"free", "low"}:
        risk_flags.append("low_price_friendly")
    elif scenario_profile.get("price_tier") == "medium":
        risk_flags.append("mid_price_pressure")
    elif scenario_profile.get("price_tier") == "high":
        risk_flags.append("high_price_pressure")
    if trust_need * scenario_profile["trust_requirement"] >= 0.35:
        risk_flags.append("trust_barrier")
    if innovation >= 0.6 and scenario_profile["innovation_fit"] >= 0.4:
        risk_flags.append("innovation_tailwind")
    if promotion_strength > 0:
        risk_flags.append("promotion_incentive")
    if financial_active and financial_market_risk * risk_aversion >= 0.35:
        risk_flags.append("financial_market_risk")
    if financial_active and liquidity_constraint * risk_aversion >= 0.35:
        risk_flags.append("liquidity_constraint")
    if financial_active and leverage_intensity * risk_aversion >= 0.30:
        risk_flags.append("leverage_risk")
    if financial_active and financial_assurance >= 0.5:
        risk_flags.append("financial_assurance")
    if competition_pressure >= 0.75:
        risk_flags.append("high_market_competition")
    if economic_pressure >= 0.6:
        risk_flags.append("economic_demand_pressure")
    if economic_tailwind >= 0.75:
        risk_flags.append("economic_tailwind")
    if market_data_active and macro_demand_signal <= 0.35:
        risk_flags.append("market_data_demand_pressure")
    elif market_data_active and macro_demand_signal >= 0.65:
        risk_flags.append("market_data_demand_tailwind")
    if market_data_active and inflation_pressure >= 0.5:
        risk_flags.append("market_data_inflation_pressure")
    if market_data_active and labor_market_pressure >= 0.5:
        risk_flags.append("market_data_labor_pressure")
    return {
        "acceptance_score": round(acceptance_score, 3),
        "adoption_probability": adoption_probability,
        "baseline_value": round(dynamic_baseline, 4),
        "risk_flags": risk_flags,
    }


def build_counterfactual_benchmark(
    traits: dict[str, float],
    scenario_profile: dict[str, Any],
    baseline_value: float,
) -> dict[str, Any]:
    baseline_probability = calculate_scenario_score(
        traits, scenario_profile, baseline_value
    )["adoption_probability"]

    def bounded_increase(value: Any, amount: float) -> float:
        return round(min(float(value or 0.0) + amount, 1.0), 3)

    cases: list[dict[str, Any]] = []

    def add_scenario_case(
        case_id: str,
        field: str,
        expected_direction: str,
        amount: float = 0.25,
    ) -> None:
        variant_profile = dict(scenario_profile)
        original_value = float(variant_profile.get(field, 0.0) or 0.0)
        variant_value = bounded_increase(original_value, amount)
        variant_profile[field] = variant_value
        probability = calculate_scenario_score(
            traits, variant_profile, baseline_value
        )["adoption_probability"]
        passed = (
            probability <= baseline_probability + 1e-9
            if expected_direction == "non_increasing"
            else probability >= baseline_probability - 1e-9
        )
        cases.append(
            {
                "case_id": case_id,
                "changed_field": field,
                "original_value": round(original_value, 3),
                "counterfactual_value": variant_value,
                "baseline_probability": baseline_probability,
                "counterfactual_probability": probability,
                "probability_delta": round(probability - baseline_probability, 3),
                "expected_direction": expected_direction,
                "passed": passed,
            }
        )

    def add_trait_case(
        case_id: str,
        field: str,
        expected_direction: str,
        amount: float = 0.20,
    ) -> None:
        variant_traits = dict(traits)
        raw_value = variant_traits.get(field, 0.5)
        original_value = float(0.5 if raw_value is None else raw_value)
        variant_value = bounded_increase(original_value, amount)
        variant_traits[field] = variant_value
        probability = calculate_scenario_score(
            variant_traits, scenario_profile, baseline_value
        )["adoption_probability"]
        passed = (
            probability <= baseline_probability + 1e-9
            if expected_direction == "non_increasing"
            else probability >= baseline_probability - 1e-9
        )
        cases.append(
            {
                "case_id": case_id,
                "changed_field": field,
                "original_value": round(original_value, 3),
                "counterfactual_value": variant_value,
                "baseline_probability": baseline_probability,
                "counterfactual_probability": probability,
                "probability_delta": round(probability - baseline_probability, 3),
                "expected_direction": expected_direction,
                "passed": passed,
            }
        )

    add_scenario_case(
        "higher_price_pressure", "price_intensity", "non_increasing"
    )
    add_scenario_case(
        "higher_privacy_pressure", "privacy_intensity", "non_increasing"
    )
    add_scenario_case(
        "higher_trust_requirement", "trust_requirement", "non_increasing"
    )
    add_scenario_case(
        "stronger_innovation_fit", "innovation_fit", "non_decreasing"
    )
    add_scenario_case(
        "stronger_free_trial", "trial_strength", "non_decreasing"
    )
    add_scenario_case(
        "stronger_promotion", "promotion_strength", "non_decreasing"
    )
    add_scenario_case(
        "higher_financial_market_risk", "financial_market_risk", "non_increasing"
    )
    add_scenario_case(
        "higher_liquidity_constraint", "liquidity_constraint", "non_increasing"
    )
    add_scenario_case(
        "stronger_financial_assurance", "financial_assurance", "non_decreasing"
    )
    add_scenario_case(
        "higher_market_inflation_pressure", "inflation_pressure", "non_increasing"
    )
    add_scenario_case(
        "higher_market_labor_pressure", "labor_market_pressure", "non_increasing"
    )
    add_scenario_case(
        "stronger_macro_demand", "macro_demand_signal", "non_decreasing"
    )
    add_trait_case(
        "higher_innovation_adoption",
        "innovation_adoption",
        "non_decreasing",
    )
    add_trait_case("higher_risk_aversion", "risk_aversion", "non_increasing")

    failed_cases = [item for item in cases if not item["passed"]]
    return {
        "version": "counterfactual_direction_benchmark_v2",
        "status": "passed" if not failed_cases else "failed",
        "baseline_probability": baseline_probability,
        "total_cases": len(cases),
        "passed_cases": len(cases) - len(failed_cases),
        "failed_cases": len(failed_cases),
        "cases": cases,
        "warning": (
            None
            if not failed_cases
            else "一个或多个反事实方向检查失败，当前规则模型存在逻辑回归。"
        ),
        "scope": "内部方向一致性检查，不代表真实市场预测准确率。",
    }


def estimate_simulation_segments(total_weight: float, score: dict[str, Any]) -> dict[str, float]:
    adoption_probability = score["adoption_probability"]
    estimated_adopters = total_weight * adoption_probability
    return {
        "estimated_adopters": round(estimated_adopters, 1),
        "estimated_resistant": round(max(total_weight - estimated_adopters, 0.0), 1),
    }


def build_simulation_explanations(
    traits: dict[str, float],
    scenario_profile: dict[str, float],
    distributions: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    key_drivers = []
    if traits.get("innovation_adoption", 0.0) >= 0.6:
        key_drivers.append("目标人群创新接受度较高，会推高早期尝试概率。")
    if traits.get("price_sensitivity", 0.0) >= 0.6 and scenario_profile["price_intensity"] > 0:
        key_drivers.append("目标人群价格敏感度较高，付费或订阅场景会形成阻力。")
    elif scenario_profile.get("price_amount") is not None:
        key_drivers.append(
            f"场景价格约为 {scenario_profile['price_amount']}，价格压力等级为 {scenario_profile['price_tier']}。"
        )
    if traits.get("privacy_concern", 0.0) >= 0.6 and scenario_profile["privacy_intensity"] > 0:
        key_drivers.append("目标人群隐私担忧较高，涉及个人数据的场景需要信任背书。")
    if traits.get("trust_need", 0.0) >= 0.6 and scenario_profile["trust_requirement"] > 0:
        key_drivers.append("该场景信任要求较高，认证、品牌和解释透明度会影响接受度。")
    if scenario_profile.get("trial_available"):
        days = scenario_profile.get("trial_days")
        trial_label = f"{days:g} 天" if isinstance(days, (int, float)) else "限时"
        key_drivers.append(f"{trial_label}免费试用降低首次体验门槛，但不等同于长期付费意愿。")
    promotion_types = scenario_profile.get("promotion_types", [])
    if promotion_types and promotion_types != ["free_trial"]:
        intro = scenario_profile.get("introductory_price_amount")
        regular = scenario_profile.get("regular_price_amount")
        effective = scenario_profile.get("effective_first_year_monthly_price")
        key_drivers.append(
            "促销降低首期进入门槛；"
            f"首期价格={intro if intro is not None else '未明确'}，"
            f"恢复后价格={regular if regular is not None else '未明确'}，"
            f"首年有效月均={effective if effective is not None else '未明确'}。"
        )
    if scenario_profile.get("financial_context_active"):
        financial_risk = scenario_profile.get("financial_market_risk", 0.0)
        liquidity = scenario_profile.get("liquidity_constraint", 0.0)
        assurance = scenario_profile.get("financial_assurance", 0.0)
        if financial_risk > 0:
            key_drivers.append(
                f"金融市场风险强度为 {financial_risk}，风险规避程度越高，采用阻力越强。"
            )
        if liquidity > 0:
            key_drivers.append(
                f"流动性约束为 {liquidity}，锁定期或赎回限制会降低灵活性。"
            )
        if assurance > 0:
            key_drivers.append(
                f"金融保障强度为 {assurance}，持牌、监管、托管或本金保障有助于降低信任门槛。"
            )
    competition = scenario_profile.get("market_competition_intensity", "unknown")
    economic_outlook = scenario_profile.get("economic_outlook", "unknown")
    if competition != "unknown":
        key_drivers.append(
            f"市场竞争强度为 {competition}；竞争越强，获客与差异化压力越大。"
        )
    if economic_outlook in {"slowdown", "recession"}:
        key_drivers.append(
            f"经济环境为 {economic_outlook}，价格敏感人群的需求压力会进一步上升。"
        )
    elif economic_outlook == "expansion":
        key_drivers.append("经济环境为 expansion，对创新产品尝试形成有限正向条件。")
    if scenario_profile.get("market_data_active"):
        key_drivers.append(
            "本次模拟绑定真实市场快照："
            f"宏观需求信号={scenario_profile.get('macro_demand_signal', 0.5)}，"
            f"通胀压力={scenario_profile.get('inflation_pressure', 0.0)}，"
            f"就业压力={scenario_profile.get('labor_market_pressure', 0.0)}；"
            "这些指标只形成有界背景调节，不等同于产品采用率。"
        )
    if not key_drivers:
        key_drivers.append("当前场景没有触发明显单一阻力，结果主要由综合 traits 决定。")

    top_age = first_distribution_value(distributions, "age_group")
    top_income = first_distribution_value(distributions, "income_band")
    explanation_tree = {
        "root": "scenario_response",
        "children": [
            {
                "factor": "population_shape",
                "evidence": [
                    f"主要年龄段：{top_age or 'unknown'}",
                    f"主要收入层：{top_income or 'unknown'}",
                ],
            },
            {
                "factor": "latent_traits",
                "evidence": [
                    f"innovation_adoption={traits.get('innovation_adoption', 'unknown')}",
                    f"price_sensitivity={traits.get('price_sensitivity', 'unknown')}",
                    f"privacy_concern={traits.get('privacy_concern', 'unknown')}",
                ],
            },
            {
                "factor": "scenario_pressure",
                "evidence": [
                    f"privacy_intensity={scenario_profile['privacy_intensity']}",
                    f"price_intensity={scenario_profile['price_intensity']}",
                    f"price_amount={scenario_profile.get('price_amount')}",
                    f"price_tier={scenario_profile.get('price_tier')}",
                    f"trial_strength={scenario_profile.get('trial_strength', 0.0)}",
                    f"promotion_strength={scenario_profile.get('promotion_strength', 0.0)}",
                    f"introductory_price={scenario_profile.get('introductory_price_amount')}",
                    f"regular_monthly_price={scenario_profile.get('regular_monthly_price')}",
                    f"effective_first_year_monthly_price={scenario_profile.get('effective_first_year_monthly_price')}",
                    f"innovation_fit={scenario_profile['innovation_fit']}",
                    f"financial_market_risk={scenario_profile.get('financial_market_risk', 0.0)}",
                    f"liquidity_constraint={scenario_profile.get('liquidity_constraint', 0.0)}",
                    f"leverage_intensity={scenario_profile.get('leverage_intensity', 0.0)}",
                    f"financial_assurance={scenario_profile.get('financial_assurance', 0.0)}",
                    f"market_competition_intensity={scenario_profile.get('market_competition_intensity', 'unknown')}",
                    f"economic_outlook={scenario_profile.get('economic_outlook', 'unknown')}",
                    f"market_context_id={scenario_profile.get('market_context_id')}",
                    f"market_data_coverage={scenario_profile.get('market_data_coverage', 0.0)}",
                    f"market_data_freshness={scenario_profile.get('market_data_freshness', 'unavailable')}",
                    f"macro_demand_signal={scenario_profile.get('macro_demand_signal', 0.5)}",
                    f"inflation_pressure={scenario_profile.get('inflation_pressure', 0.0)}",
                    f"labor_market_pressure={scenario_profile.get('labor_market_pressure', 0.0)}",
                ],
            },
        ],
    }
    return {"key_drivers": key_drivers, "explanation_tree": explanation_tree}


def first_distribution_value(
    distributions: dict[str, list[dict[str, Any]]],
    key: str,
) -> str | None:
    values = distributions.get(key) or []
    if not values:
        return None
    return values[0].get("value")


def list_simulations(connection: sqlite3.Connection, cohort_id: str | None = None) -> list[dict[str, Any]]:
    if cohort_id:
        rows = connection.execute(
            """
            SELECT *
            FROM simulation_runs
            WHERE cohort_id = ?
            ORDER BY created_at DESC
            LIMIT 25
            """,
            (cohort_id,),
        ).fetchall()
    else:
        rows = connection.execute(
            """
            SELECT *
            FROM simulation_runs
            ORDER BY created_at DESC
            LIMIT 25
            """
        ).fetchall()
    return [
        {
            "simulation_id": row["simulation_id"],
            "cohort_id": row["cohort_id"],
            "scenario": row["scenario"],
            "model_version": row["model_version"],
            "result": json.loads(row["result_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def comparison_filters_may_overlap(
    left_filters: dict[str, Any], right_filters: dict[str, Any]
) -> bool:
    for field in (
        "country",
        "province",
        "city",
        "county",
        "year",
        "age_group",
        "gender",
        "urban_rural",
        "education_level",
        "income_band",
        "version",
    ):
        left = left_filters.get(field)
        right = right_filters.get(field)
        if left not in (None, "") and right not in (None, "") and left != right:
            return False
    left_traits = left_filters.get("traits") or {}
    right_traits = right_filters.get("traits") or {}
    for trait_name in set(left_traits) & set(right_traits):
        left_range = left_traits.get(trait_name) or {}
        right_range = right_traits.get(trait_name) or {}
        left_min = float(left_range.get("gte", 0.0) or 0.0)
        left_max = float(left_range.get("lte", 1.0) if left_range.get("lte") is not None else 1.0)
        right_min = float(right_range.get("gte", 0.0) or 0.0)
        right_max = float(right_range.get("lte", 1.0) if right_range.get("lte") is not None else 1.0)
        if left_max < right_min or right_max < left_min:
            return False
    return True


def factor_contribution_map(simulation: dict[str, Any]) -> dict[str, float]:
    graph = simulation.get("factor_graph") or {}
    labels = {
        node.get("node_id"): node.get("label", node.get("node_id"))
        for node in graph.get("nodes", [])
    }
    return {
        str(labels.get(edge.get("source_node_id"), edge.get("source_node_id"))): round(
            float(edge.get("contribution", 0.0)), 4
        )
        for edge in graph.get("edges", [])
        if edge.get("target_node_id") == "outcome:adoption_probability"
    }


def comparison_cohort_summary(
    cohort: dict[str, Any], simulation: dict[str, Any]
) -> dict[str, Any]:
    cohort_result = cohort.get("result", {})
    population_basis = cohort_result.get("population_basis", {})
    trait_calibration = cohort_result.get("trait_calibration", {})
    joint_trait_model = cohort_result.get("joint_trait_model", {})
    llm_result = simulation.get("llm_agent_simulation") or {}
    journey = simulation.get("behavior_journey") or {}
    journey_stages = {
        item.get("stage"): item
        for item in journey.get("stage_results", [])
        if item.get("stage")
    }
    journey_target_stage = journey.get("target_stage")
    journey_target = journey_stages.get(journey_target_stage, {})
    journey_target_probability = journey_target.get(
        "hybrid_unconditional_probability",
        journey_target.get("rule_unconditional_probability"),
    )
    final_prediction = resolve_final_prediction(simulation)
    probability = float(final_prediction.get("adoption_probability", 0.0))
    confidence = float(
        cohort_result.get("confidence_summary", {}).get("overall", 0.0) or 0.0
    )
    generation_coverage = float(
        population_basis.get("agent_generation_coverage", 0.0) or 0.0
    )
    risk_count = len(simulation.get("risk_flags", []))
    priority_score = max(
        0.0,
        min(
            1.0,
            0.70 * probability
            + 0.20 * confidence
            + 0.10 * generation_coverage
            - min(0.03 * risk_count, 0.12),
        ),
    )
    return {
        "cohort_id": cohort["cohort_id"],
        "cohort_name": cohort["name"],
        "simulation_id": simulation["simulation_id"],
        "filters": cohort.get("filters", {}),
        "matched_agents": int(simulation.get("matched_agents", 0)),
        "total_weight": round(float(simulation.get("total_weight", 0.0)), 3),
        "population_basis": {
            "population_base_version_id": population_basis.get(
                "population_base_version_id"
            ),
            "scope_key": population_basis.get("scope_key"),
            "region_level": population_basis.get("region_level"),
            "geography_coverage": population_basis.get("geography_coverage"),
            "agent_generation_coverage": generation_coverage,
            "warnings": population_basis.get("warnings", []),
        },
        "trait_calibration_version_id": trait_calibration.get(
            "trait_calibration_version_id"
        ),
        "trait_joint_model_version_id": joint_trait_model.get(
            "trait_joint_model_version_id"
        ),
        "feedback_calibration_version_id": simulation.get("calibration", {})
        .get("model", {})
        .get("calibration_version_id"),
        "average_traits": cohort_result.get("average_traits", {}),
        "baseline_probability": round(
            float(simulation.get("baseline_profile", {}).get("value", 0.0)), 4
        ),
        "baseline_profile": simulation.get("baseline_profile", {}),
        "rule_probability": round(
            float(simulation.get("adoption_probability", 0.0)), 4
        ),
        "llm_probability": llm_result.get("llm_probability"),
        "llm_signal_mode": llm_result.get("blend", {}).get("version"),
        "llm_effective_delta": llm_result.get(
            "sample_hybrid_vs_rule_delta"
        ),
        "hybrid_probability": llm_result.get("hybrid_probability"),
        "final_probability": round(probability, 4),
        "final_source": final_prediction.get("source", "rule_calibrated"),
        "journey_target_stage": journey_target_stage,
        "journey_target_stage_label": journey.get("target_stage_label"),
        "journey_target_probability": (
            round(float(journey_target_probability), 4)
            if journey_target_probability is not None
            else None
        ),
        "journey_target_population": journey_target.get(
            "hybrid_reached_population",
            journey_target.get("reached_population"),
        ),
        "journey_bottleneck_stage": journey.get("bottleneck_stage"),
        "journey_stage_probabilities": {
            stage: round(
                float(
                    item.get(
                        "hybrid_unconditional_probability",
                        item.get("rule_unconditional_probability", 0.0),
                    )
                ),
                4,
            )
            for stage, item in journey_stages.items()
        },
        "estimated_adopters": round(
            float(final_prediction.get("estimated_adopters", 0.0)), 1
        ),
        "confidence": round(confidence, 4),
        "risk_flags": simulation.get("risk_flags", []),
        "factor_contributions": factor_contribution_map(simulation),
        "llm_sampling": {
            "requested_sample_size": llm_result.get("requested_sample_size"),
            "actual_sample_size": llm_result.get("actual_sample_size"),
            "llm_success_count": llm_result.get("llm_success_count"),
            "weighted_confidence": llm_result.get("weighted_confidence"),
            "convergence": llm_result.get("convergence", {}),
        },
        "priority_score": round(priority_score, 4),
    }


def build_comparison_analysis(
    cohorts: list[dict[str, Any]], simulations: list[dict[str, Any]]
) -> dict[str, Any]:
    summaries = [
        comparison_cohort_summary(cohort, simulation)
        for cohort, simulation in zip(cohorts, simulations)
    ]
    pairwise: list[dict[str, Any]] = []
    overlap_pairs: list[dict[str, Any]] = []
    for left_index, left in enumerate(summaries):
        for right in summaries[left_index + 1 :]:
            trait_names = sorted(
                set(left["average_traits"]) | set(right["average_traits"])
            )
            factor_names = sorted(
                set(left["factor_contributions"])
                | set(right["factor_contributions"])
            )
            may_overlap = comparison_filters_may_overlap(
                left["filters"], right["filters"]
            )
            comparison = {
                "left_cohort_id": left["cohort_id"],
                "left_cohort_name": left["cohort_name"],
                "right_cohort_id": right["cohort_id"],
                "right_cohort_name": right["cohort_name"],
                "final_probability_delta": round(
                    left["final_probability"] - right["final_probability"], 4
                ),
                "journey_target_probability_delta": (
                    round(
                        float(left["journey_target_probability"])
                        - float(right["journey_target_probability"]),
                        4,
                    )
                    if left.get("journey_target_probability") is not None
                    and right.get("journey_target_probability") is not None
                    and left.get("journey_target_stage")
                    == right.get("journey_target_stage")
                    else None
                ),
                "baseline_delta": round(
                    left["baseline_probability"] - right["baseline_probability"],
                    4,
                ),
                "confidence_delta": round(
                    left["confidence"] - right["confidence"], 4
                ),
                "population_delta": round(
                    left["total_weight"] - right["total_weight"], 3
                ),
                "trait_deltas": {
                    name: round(
                        float(left["average_traits"].get(name, 0.0))
                        - float(right["average_traits"].get(name, 0.0)),
                        4,
                    )
                    for name in trait_names
                },
                "factor_deltas": {
                    name: round(
                        float(left["factor_contributions"].get(name, 0.0))
                        - float(right["factor_contributions"].get(name, 0.0)),
                        4,
                    )
                    for name in factor_names
                },
                "may_overlap": may_overlap,
            }
            pairwise.append(comparison)
            if may_overlap:
                overlap_pairs.append(
                    {
                        "left": left["cohort_name"],
                        "right": right["cohort_name"],
                        "warning": "Filters do not prove these Cohorts are disjoint; do not add their represented populations.",
                    }
                )

    adoption_ranking = sorted(
        summaries, key=lambda item: item["final_probability"], reverse=True
    )
    journey_target_ranking = sorted(
        [
            item
            for item in summaries
            if item.get("journey_target_probability") is not None
        ],
        key=lambda item: float(item["journey_target_probability"]),
        reverse=True,
    )
    priority_ranking = sorted(
        summaries, key=lambda item: item["priority_score"], reverse=True
    )
    confidence_ranking = sorted(
        summaries, key=lambda item: item["confidence"], reverse=True
    )
    recommendations: list[str] = []
    if priority_ranking:
        leader = priority_ranking[0]
        recommendations.append(
            f"Prioritize {leader['cohort_name']} for a controlled pilot; its heuristic priority score is {leader['priority_score']:.3f}."
        )
    if adoption_ranking and len(adoption_ranking) > 1:
        spread = adoption_ranking[0]["final_probability"] - adoption_ranking[-1][
            "final_probability"
        ]
        recommendations.append(
            f"The predicted adoption spread is {spread * 100:.1f} percentage points; tailor positioning by Cohort rather than using one aggregate message."
        )
    risky = [item["cohort_name"] for item in summaries if item["risk_flags"]]
    if risky:
        recommendations.append(
            "Review risk controls before launch for: " + ", ".join(risky) + "."
        )
    if overlap_pairs:
        recommendations.append(
            "Some Cohorts may overlap. Compare rates and drivers, but do not sum represented population or estimated adopters."
        )
    return {
        "cohorts": summaries,
        "pairwise_differences": pairwise,
        "rankings": {
            "adoption": [item["cohort_id"] for item in adoption_ranking],
            "journey_target": [
                item["cohort_id"] for item in journey_target_ranking
            ],
            "priority": [item["cohort_id"] for item in priority_ranking],
            "confidence": [item["cohort_id"] for item in confidence_ranking],
        },
        "overlap": {
            "may_overlap": bool(overlap_pairs),
            "pairs": overlap_pairs,
            "population_total_is_additive": False,
        },
        "priority_method": {
            "type": "decision_support_heuristic",
            "formula": "0.70*final_probability + 0.20*confidence + 0.10*agent_generation_coverage - risk_penalty",
            "warning": "This ranking is an explicit planning heuristic, not a validated causal or statistical estimator.",
        },
        "recommendations": recommendations,
    }


def run_cohort_comparison(
    connection: sqlite3.Connection,
    name: str,
    cohort_ids: list[str],
    scenario: str,
    model_version: str = "v1_trait_rules",
) -> dict[str, Any]:
    clean_ids = [str(value).strip() for value in cohort_ids if str(value).strip()]
    if len(clean_ids) < 2 or len(clean_ids) > 6:
        raise ValueError("Select between 2 and 6 Cohorts.")
    if len(set(clean_ids)) != len(clean_ids):
        raise ValueError("Each selected Cohort must be unique.")
    if not scenario.strip():
        raise ValueError("Scenario is required.")
    cohorts: list[dict[str, Any]] = []
    for cohort_id in clean_ids:
        cohort = get_cohort(connection, cohort_id)
        if cohort is None:
            raise ValueError(f"Cohort not found: {cohort_id}")
        if int(cohort.get("matched_agents", 0)) <= 0:
            raise ValueError(f"Cohort has no matched Agents: {cohort['name']}")
        cohorts.append(cohort)
    simulations = [
        run_cohort_simulation(connection, cohort["cohort_id"], scenario, model_version)
        for cohort in cohorts
    ]
    if any(simulation is None for simulation in simulations):
        raise ValueError("One or more Cohort simulations could not be created.")
    simulation_values = [simulation for simulation in simulations if simulation]
    analysis = build_comparison_analysis(cohorts, simulation_values)
    population_versions = {
        item["population_basis"].get("population_base_version_id")
        for item in analysis["cohorts"]
    }
    trait_versions = {
        item.get("trait_calibration_version_id") for item in analysis["cohorts"]
    }
    joint_trait_versions = {
        item.get("trait_joint_model_version_id") for item in analysis["cohorts"]
    }
    compatibility = {
        "is_comparable": (
            len(population_versions) == 1
            and len(trait_versions) == 1
            and len(joint_trait_versions) == 1
        ),
        "same_scenario": True,
        "same_model_version": True,
        "population_base_version_ids": sorted(
            str(value) for value in population_versions if value
        ),
        "trait_calibration_version_ids": sorted(
            str(value) for value in trait_versions if value
        ),
        "trait_joint_model_version_ids": sorted(
            str(value) for value in joint_trait_versions if value
        ),
        "feedback_calibration_version_ids": {
            item["cohort_id"]: item.get("feedback_calibration_version_id")
            for item in analysis["cohorts"]
        },
        "statistical_scopes": sorted(
            {
                str(item["population_basis"].get("scope_key"))
                for item in analysis["cohorts"]
            }
        ),
        "note": "Cohort-specific feedback calibration may differ and is disclosed per row; this is part of each Cohort model state.",
    }
    if not compatibility["is_comparable"]:
        raise ValueError(
            "Selected Cohorts do not share the active population and trait versions. Refresh them before comparison."
        )
    created_at = datetime.now(timezone.utc).isoformat()
    comparison_name = name.strip() or "Cohort comparison"
    comparison_id = stable_id(
        "comparison", comparison_name, json.dumps(clean_ids), scenario, created_at
    )
    result = {
        "comparison_id": comparison_id,
        "name": comparison_name,
        "scenario": scenario.strip(),
        "model_version": model_version,
        "cohort_ids": clean_ids,
        "simulation_ids": [item["simulation_id"] for item in simulation_values],
        "compatibility": compatibility,
        **analysis,
        "created_at": created_at,
        "updated_at": created_at,
    }
    connection.execute(
        """
        INSERT INTO cohort_comparisons (
            comparison_id, name, scenario, model_version, cohort_ids_json,
            result_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            comparison_id,
            comparison_name,
            scenario.strip(),
            model_version,
            json.dumps(clean_ids, ensure_ascii=False),
            json.dumps(result, ensure_ascii=False),
            created_at,
            created_at,
        ),
    )
    connection.commit()
    return result


def get_cohort_comparison(
    connection: sqlite3.Connection, comparison_id: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT result_json FROM cohort_comparisons WHERE comparison_id = ?",
        (comparison_id,),
    ).fetchone()
    return json.loads(row["result_json"]) if row else None


def list_cohort_comparisons(
    connection: sqlite3.Connection, limit: int = 25
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT comparison_id, name, scenario, model_version, cohort_ids_json,
               created_at, updated_at
        FROM cohort_comparisons
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [
        {
            **row_to_dict(row),
            "cohort_ids": json.loads(row["cohort_ids_json"]),
        }
        for row in rows
    ]


def refresh_cohort_comparison(
    connection: sqlite3.Connection, comparison_id: str
) -> dict[str, Any] | None:
    current = get_cohort_comparison(connection, comparison_id)
    if current is None:
        return None
    cohorts = [get_cohort(connection, value) for value in current["cohort_ids"]]
    simulations = [
        get_simulation(connection, value) for value in current["simulation_ids"]
    ]
    if any(value is None for value in cohorts + simulations):
        raise ValueError("Comparison references a missing Cohort or simulation.")
    analysis = build_comparison_analysis(
        [value for value in cohorts if value],
        [value for value in simulations if value],
    )
    updated_at = datetime.now(timezone.utc).isoformat()
    result = {**current, **analysis, "updated_at": updated_at}
    connection.execute(
        "UPDATE cohort_comparisons SET result_json = ?, updated_at = ? WHERE comparison_id = ?",
        (json.dumps(result, ensure_ascii=False), updated_at, comparison_id),
    )
    connection.commit()
    return result


def build_comparison_report_markdown(
    title: str, comparison: dict[str, Any]
) -> str:
    compatibility = comparison.get("compatibility", {})
    rows = []
    adoption_ranks = {
        cohort_id: index
        for index, cohort_id in enumerate(
            comparison.get("rankings", {}).get("adoption", []), start=1
        )
    }
    for item in comparison.get("cohorts", []):
        llm_display = (
            "-"
            if item.get("llm_probability") is None
            else (
                f"{float(item['llm_probability']) * 100:.1f}% candidate "
                f"({float(item.get('llm_effective_delta') or 0.0) * 100:+.1f} pp effective)"
                if item.get("llm_signal_mode") == LLM_RESIDUAL_BLEND_VERSION
                else f"{float(item['llm_probability']) * 100:.1f}%"
            )
        )
        rows.append(
            f"| {adoption_ranks.get(item['cohort_id'], '-')} | {item['cohort_name']} | {item['total_weight']:,.1f} | "
            f"{item['baseline_probability'] * 100:.1f}% | {item['rule_probability'] * 100:.1f}% | "
            f"{llm_display} | "
            f"{item['final_probability'] * 100:.1f}% ({item['final_source']}) | "
            f"{item.get('journey_target_stage_label') or item.get('journey_target_stage') or '-'} | "
            f"{float(item.get('journey_target_probability') or 0) * 100:.1f}% | "
            f"{item['confidence']:.3f} | {item['priority_score']:.3f} |"
        )
    differences = []
    for item in comparison.get("pairwise_differences", []):
        journey_delta = item.get("journey_target_probability_delta")
        journey_delta_text = (
            f"{float(journey_delta) * 100:+.1f} pp"
            if journey_delta is not None
            else "not comparable (different target stages)"
        )
        differences.append(
            f"- {item['left_cohort_name']} minus {item['right_cohort_name']}: "
            f"final probability {item['final_probability_delta'] * 100:+.1f} pp; "
            f"journey target {journey_delta_text}; "
            f"baseline {item['baseline_delta'] * 100:+.1f} pp; "
            f"confidence {item['confidence_delta']:+.3f}; "
            f"may overlap: {'yes' if item['may_overlap'] else 'no'}."
        )
    recommendations = [
        f"- {item}" for item in comparison.get("recommendations", [])
    ]
    overlap = comparison.get("overlap", {})
    return "\n".join(
        [
            f"# {title}",
            "",
            "## 1. Comparison setup",
            f"- Scenario: {comparison.get('scenario', '')}",
            f"- Model version: {comparison.get('model_version', '')}",
            f"- Cohorts compared: {len(comparison.get('cohorts', []))}",
            f"- Comparable versions: {'yes' if compatibility.get('is_comparable') else 'no'}",
            f"- Population base: {', '.join(compatibility.get('population_base_version_ids', [])) or 'unknown'}",
            f"- Trait calibration: {', '.join(compatibility.get('trait_calibration_version_ids', [])) or 'unknown'}",
            "",
            "## 2. Unified results",
            "| Rank | Cohort | Represented population | Baseline | Rule | LLM signal | Final | Journey target | Target reach | Confidence | Pilot priority |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
            *rows,
            "",
            "The final column uses the calibrated Rule result until LLM Agents are run; new runs then apply a quality-weighted bounded LLM residual.",
            "",
            "## 3. Pairwise differences",
            *(differences or ["- No pairwise differences available."]),
            "",
            "## 4. Ranking and recommendations",
            *(recommendations or ["- No recommendation available."]),
            "",
            "## 5. Population overlap and limitations",
            f"- Cohort overlap risk detected: {'yes' if overlap.get('may_overlap') else 'no'}",
            "- Represented populations and estimated adopters must not be summed across Cohorts because Cohorts can overlap.",
            f"- Priority method: {comparison.get('priority_method', {}).get('formula', '')}",
            f"- Method warning: {comparison.get('priority_method', {}).get('warning', '')}",
            "- Results simulate group-level distributions. They do not predict identifiable individuals and are not causal estimates.",
        ]
    )


def generate_comparison_report(
    connection: sqlite3.Connection,
    comparison_id: str,
    title: str | None = None,
) -> dict[str, Any] | None:
    comparison = refresh_cohort_comparison(connection, comparison_id)
    if comparison is None:
        return None
    report_title = title.strip() if title and title.strip() else f"{comparison['name']} report"
    markdown = build_comparison_report_markdown(report_title, comparison)
    created_at = datetime.now(timezone.utc).isoformat()
    report_id = stable_id(
        "comparison-report", comparison_id, report_title, created_at
    )
    connection.execute(
        """
        INSERT INTO comparison_reports (
            comparison_report_id, comparison_id, title, report_markdown, created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (report_id, comparison_id, report_title, markdown, created_at),
    )
    connection.commit()
    return {
        "comparison_report_id": report_id,
        "comparison_id": comparison_id,
        "title": report_title,
        "report_markdown": markdown,
        "created_at": created_at,
    }


def generate_report(
    connection: sqlite3.Connection,
    simulation_id: str,
    title: str | None = None,
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM simulation_runs WHERE simulation_id = ?",
        (simulation_id,),
    ).fetchone()
    if row is None:
        return None

    simulation_result = json.loads(row["result_json"])
    cohort = get_cohort(connection, row["cohort_id"])
    if cohort is None:
        return None

    report_title = title or f"{simulation_result['cohort_name']} 场景模拟报告"
    feedback = list_calibration_feedback(connection, simulation_id=simulation_id, limit=10)
    journey_id = (simulation_result.get("behavior_journey") or {}).get(
        "journey_id"
    )
    if journey_id:
        simulation_result["behavior_journey_feedback"] = list_stage_feedback(
            connection,
            journey_id,
        )
    markdown = build_report_markdown(report_title, cohort, simulation_result, feedback)
    created_at = datetime.now(timezone.utc).isoformat()
    report_id = stable_id("report", simulation_id, report_title, created_at)
    connection.execute(
        """
        INSERT INTO reports (
            report_id, simulation_id, cohort_id, title, report_markdown, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            report_id,
            simulation_id,
            row["cohort_id"],
            report_title,
            markdown,
            created_at,
        ),
    )
    connection.commit()
    return {
        "report_id": report_id,
        "simulation_id": simulation_id,
        "cohort_id": row["cohort_id"],
        "title": report_title,
        "report_markdown": markdown,
        "created_at": created_at,
    }


def list_reports(connection: sqlite3.Connection, limit: int = 25) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT report_id, simulation_id, cohort_id, title, created_at
        FROM reports
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [row_to_dict(row) for row in rows]


def get_report(connection: sqlite3.Connection, report_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM reports WHERE report_id = ?",
        (report_id,),
    ).fetchone()
    if row is None:
        return None
    return row_to_dict(row)


def save_calibration_feedback(
    connection: sqlite3.Connection,
    simulation_id: str,
    actual_adoption_rate: float,
    observed_flags: list[str],
    notes: str,
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM simulation_runs WHERE simulation_id = ?",
        (simulation_id,),
    ).fetchone()
    if row is None:
        return None
    simulation = json.loads(row["result_json"])
    llm_result = simulation.get("llm_agent_simulation", {})
    if llm_result.get("hybrid_probability") is not None:
        predicted = float(llm_result["hybrid_probability"])
        prediction_source = "llm_hybrid"
    else:
        predicted = float(simulation.get("adoption_probability", 0.0))
        prediction_source = "rule_calibrated"
    error = round(actual_adoption_rate - predicted, 4)
    recommendation = build_calibration_recommendation(
        simulation,
        actual_adoption_rate,
        error,
        observed_flags,
        notes,
    )
    recommendation["prediction_source"] = prediction_source
    created_at = datetime.now(timezone.utc).isoformat()
    feedback_id = stable_id("feedback", simulation_id, actual_adoption_rate, created_at)
    connection.execute(
        """
        INSERT INTO calibration_feedback (
            feedback_id, simulation_id, cohort_id, predicted_adoption_rate,
            actual_adoption_rate, prediction_error, observed_flags_json, notes,
            recommendation_json, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            feedback_id,
            simulation_id,
            row["cohort_id"],
            predicted,
            actual_adoption_rate,
            error,
            json.dumps(observed_flags, ensure_ascii=False),
            notes,
            json.dumps(recommendation, ensure_ascii=False),
            created_at,
        ),
    )
    calibration_version = refresh_calibration_version(connection, row["cohort_id"])
    connection.commit()
    return {
        "feedback_id": feedback_id,
        "simulation_id": simulation_id,
        "cohort_id": row["cohort_id"],
        "predicted_adoption_rate": predicted,
        "actual_adoption_rate": actual_adoption_rate,
        "prediction_error": error,
        "prediction_source": prediction_source,
        "observed_flags": observed_flags,
        "notes": notes,
        "recommendation": recommendation,
        "calibration_version": calibration_version,
        "created_at": created_at,
    }


def list_calibration_feedback(
    connection: sqlite3.Connection,
    simulation_id: str | None = None,
    cohort_id: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    where_parts = []
    params: list[Any] = []
    if simulation_id:
        where_parts.append("simulation_id = ?")
        params.append(simulation_id)
    if cohort_id:
        where_parts.append("cohort_id = ?")
        params.append(cohort_id)
    where_sql = "WHERE " + " AND ".join(where_parts) if where_parts else ""
    rows = connection.execute(
        f"""
        SELECT *
        FROM calibration_feedback
        {where_sql}
        ORDER BY created_at DESC
        LIMIT ?
        """,
        [*params, limit],
    ).fetchall()
    return [serialize_feedback_row(row) for row in rows]


def serialize_feedback_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "feedback_id": row["feedback_id"],
        "simulation_id": row["simulation_id"],
        "cohort_id": row["cohort_id"],
        "predicted_adoption_rate": row["predicted_adoption_rate"],
        "actual_adoption_rate": row["actual_adoption_rate"],
        "prediction_error": row["prediction_error"],
        "observed_flags": json.loads(row["observed_flags_json"]),
        "notes": row["notes"],
        "recommendation": json.loads(row["recommendation_json"]),
        "created_at": row["created_at"],
    }


def refresh_calibration_version(
    connection: sqlite3.Connection,
    cohort_id: str,
    limit: int = 20,
) -> dict[str, Any]:
    feedback = list_calibration_feedback(connection, cohort_id=cohort_id, limit=limit)
    model = build_calibration_model(cohort_id, feedback)
    created_at = datetime.now(timezone.utc).isoformat()
    calibration_version_id = stable_id(
        "calibration",
        cohort_id,
        json.dumps(model["source_feedback_ids"], sort_keys=True),
        created_at,
    )
    connection.execute(
        """
        INSERT INTO calibration_versions (
            calibration_version_id, cohort_id, source_feedback_ids_json,
            feedback_count, average_prediction_error, trait_delta_json,
            scenario_delta_json, behavior_delta_json, confidence_delta_json,
            confidence, note, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            calibration_version_id,
            cohort_id,
            json.dumps(model["source_feedback_ids"], ensure_ascii=False),
            model["feedback_count"],
            model["average_prediction_error"],
            json.dumps(model["trait_delta"], ensure_ascii=False),
            json.dumps(model["scenario_delta"], ensure_ascii=False),
            json.dumps(model["behavior_delta"], ensure_ascii=False),
            json.dumps(model["confidence_delta"], ensure_ascii=False),
            model["confidence"],
            model["note"],
            created_at,
        ),
    )
    return {
        **model,
        "calibration_version_id": calibration_version_id,
        "created_at": created_at,
    }


def get_latest_calibration_version(
    connection: sqlite3.Connection,
    cohort_id: str,
) -> dict[str, Any] | None:
    row = connection.execute(
        """
        SELECT *
        FROM calibration_versions
        WHERE cohort_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (cohort_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "calibration_version_id": row["calibration_version_id"],
        "cohort_id": row["cohort_id"],
        "source_feedback_ids": json.loads(row["source_feedback_ids_json"]),
        "feedback_count": row["feedback_count"],
        "average_prediction_error": row["average_prediction_error"],
        "trait_delta": json.loads(row["trait_delta_json"]),
        "scenario_delta": json.loads(row["scenario_delta_json"]),
        "behavior_delta": json.loads(row["behavior_delta_json"]),
        "confidence_delta": json.loads(row["confidence_delta_json"]),
        "confidence": row["confidence"],
        "note": row["note"],
        "created_at": row["created_at"],
    }


def build_calibration_model(
    cohort_id: str,
    feedback: list[dict[str, Any]],
) -> dict[str, Any]:
    if not feedback:
        return empty_calibration_model(cohort_id)

    newest_first = feedback[:20]
    feedback_count = len(newest_first)
    average_error = round(
        sum(float(item["prediction_error"]) for item in newest_first) / feedback_count,
        4,
    )
    direction = "under_predicted" if average_error > 0 else "over_predicted"
    flag_weights: dict[str, float] = {}
    for index, item in enumerate(reversed(newest_first), start=1):
        recency_weight = 0.65 + (index / feedback_count) * 0.35
        for flag in item.get("observed_flags", []):
            flag_weights[flag] = flag_weights.get(flag, 0.0) + recency_weight

    confidence = round(min(0.15 + feedback_count * 0.08, 0.75), 3)
    base_magnitude = min(max(abs(average_error) * 0.35, 0.01), 0.06)
    trait_delta: dict[str, float] = {}
    scenario_delta: dict[str, float] = {}
    confidence_delta: dict[str, float] = {}

    if direction == "over_predicted":
        if flag_weights.get("price_resistance"):
            trait_delta["price_sensitivity"] = base_magnitude
            scenario_delta["price_intensity"] = base_magnitude
        if flag_weights.get("privacy_resistance"):
            trait_delta["privacy_concern"] = base_magnitude
            scenario_delta["privacy_intensity"] = base_magnitude
        if flag_weights.get("trust_barrier"):
            trait_delta["trust_need"] = base_magnitude
            scenario_delta["trust_requirement"] = base_magnitude
        confidence_delta = {key: -0.02 for key in trait_delta}
    else:
        if flag_weights.get("innovation_tailwind"):
            trait_delta["innovation_adoption"] = base_magnitude
            scenario_delta["innovation_fit"] = base_magnitude
        if flag_weights.get("low_price_friendly"):
            trait_delta["price_sensitivity"] = -base_magnitude
            scenario_delta["price_intensity"] = -base_magnitude
        if flag_weights.get("social_tailwind"):
            trait_delta["social_influence"] = base_magnitude
            scenario_delta["social_spread"] = base_magnitude
        confidence_delta = {key: 0.02 for key in trait_delta}

    behavior_delta = {
        "adoption_probability_bias": round(
            max(min(average_error * confidence * 0.75, 0.08), -0.08),
            4,
        )
    }
    note = (
        "Calibration applies bounded cohort-level deltas from recent feedback. "
        "It is an MVP overlay, not a retrained probabilistic model."
    )
    return {
        "calibration_version_id": None,
        "cohort_id": cohort_id,
        "source_feedback_ids": [item["feedback_id"] for item in newest_first],
        "feedback_count": feedback_count,
        "average_prediction_error": average_error,
        "trait_delta": round_delta_map(trait_delta),
        "scenario_delta": round_delta_map(scenario_delta),
        "behavior_delta": behavior_delta,
        "confidence_delta": round_delta_map(confidence_delta),
        "confidence": confidence,
        "note": note,
        "created_at": None,
    }


def round_delta_map(values: dict[str, float]) -> dict[str, float]:
    return {
        key: round(max(min(value, 0.08), -0.08), 4)
        for key, value in sorted(values.items())
        if value
    }


def build_calibration_recommendation(
    simulation: dict[str, Any],
    actual_adoption_rate: float,
    prediction_error: float,
    observed_flags: list[str],
    notes: str,
) -> dict[str, Any]:
    predicted = simulation.get("adoption_probability", 0.0)
    abs_error = abs(prediction_error)
    if abs_error < 0.05:
        error_level = "low"
    elif abs_error < 0.15:
        error_level = "medium"
    else:
        error_level = "high"

    direction = "under_predicted" if prediction_error > 0 else "over_predicted"
    recommendations = []
    trait_adjustments = {}
    scenario_weight_adjustments = {}
    observed_set = set(observed_flags)
    predicted_flags = set(simulation.get("risk_flags", []))

    if direction == "over_predicted":
        recommendations.append("模型高估了接受度，应检查价格、隐私或信任阻力是否被低估。")
    else:
        recommendations.append("模型低估了接受度，应检查创新吸引力、低价友好或渠道因素是否被低估。")

    if "price_resistance" in observed_set and "price_resistance" not in predicted_flags:
        trait_adjustments["price_sensitivity"] = "+0.02 to +0.05"
        scenario_weight_adjustments["price_intensity"] = "+0.05"
        recommendations.append("真实反馈显示价格阻力更强，建议提高该 cohort 的 price_sensitivity 或价格权重。")
    if "privacy_resistance" in observed_set and "privacy_resistance" not in predicted_flags:
        trait_adjustments["privacy_concern"] = "+0.02 to +0.05"
        scenario_weight_adjustments["privacy_intensity"] = "+0.05"
        recommendations.append("真实反馈显示隐私阻力更强，建议提高 privacy_concern 或隐私场景权重。")
    if "trust_barrier" in observed_set and "trust_barrier" not in predicted_flags:
        trait_adjustments["trust_need"] = "+0.02 to +0.05"
        scenario_weight_adjustments["trust_requirement"] = "+0.05"
        recommendations.append("真实反馈显示信任门槛更强，建议提高 trust_need 或信任权重。")
    if "innovation_tailwind" in observed_set and "innovation_tailwind" not in predicted_flags:
        trait_adjustments["innovation_adoption"] = "+0.02 to +0.05"
        scenario_weight_adjustments["innovation_fit"] = "+0.05"
        recommendations.append("真实反馈显示创新吸引力更强，建议提高 innovation_adoption 或创新匹配权重。")
    if not recommendations:
        recommendations.append("建议继续收集更多反馈样本，再进行参数校准。")

    return {
        "predicted_adoption_rate": predicted,
        "actual_adoption_rate": actual_adoption_rate,
        "prediction_error": prediction_error,
        "error_level": error_level,
        "direction": direction,
        "trait_adjustments": trait_adjustments,
        "scenario_weight_adjustments": scenario_weight_adjustments,
        "recommendations": recommendations,
        "notes_used": bool(notes.strip()),
    }


def resolve_final_prediction(simulation: dict[str, Any]) -> dict[str, Any]:
    stored = simulation.get("final_prediction") or {}
    if stored.get("source") == "llm_hybrid":
        return stored
    llm_result = simulation.get("llm_agent_simulation") or {}
    if llm_result.get("hybrid_probability") is not None:
        probability = float(llm_result["hybrid_probability"])
        total_weight = float(simulation.get("total_weight", 0.0))
        return {
            "source": "llm_hybrid",
            "adoption_probability": probability,
            "estimated_adopters": round(total_weight * probability, 1),
            "estimated_resistant": round(total_weight * (1.0 - probability), 1),
            "rule_baseline_probability": float(simulation.get("adoption_probability", 0.0)),
            "llm_probability": llm_result.get("llm_probability"),
        }
    return {
        "source": "rule_calibrated",
        "adoption_probability": float(simulation.get("adoption_probability", 0.0)),
        "estimated_adopters": float(simulation.get("estimated_adopters", 0.0)),
        "estimated_resistant": float(simulation.get("estimated_resistant", 0.0)),
        "rule_baseline_probability": float(simulation.get("adoption_probability", 0.0)),
        "llm_probability": None,
    }


def format_behavior_journey_for_report(
    journey: dict[str, Any],
    stage_feedback: list[dict[str, Any]] | None = None,
) -> str:
    if not journey:
        return "- 本次结果未记录多阶段行为旅程。"
    rows = [
        "| Stage | Conditional | Cumulative | Reached population | Drop-off | Confidence | Evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for stage in journey.get("stage_results", []):
        conditional = float(
            stage.get(
                "hybrid_conditional_probability",
                stage.get("rule_conditional_probability", 0.0),
            )
        )
        cumulative = float(
            stage.get(
                "hybrid_unconditional_probability",
                stage.get("rule_unconditional_probability", 0.0),
            )
        )
        reached = float(
            stage.get(
                "hybrid_reached_population",
                stage.get("reached_population", 0.0),
            )
        )
        drop_off = float(
            stage.get(
                "hybrid_drop_off_population",
                stage.get("drop_off_population", 0.0),
            )
        )
        evidence = (
            stage.get("llm_reason")
            or (stage.get("top_drivers") or [{}])[0].get("explanation")
            or (stage.get("top_barriers") or [{}])[0].get("explanation")
            or "transparent stage prior"
        )
        stage_model = stage.get("baseline_model", {})
        evidence = (
            f"{evidence}; baseline={stage_model.get('baseline_model_id', stage.get('source'))}; "
            f"status={stage.get('scientific_status', 'unvalidated')}; "
            f"observed n={float(stage_model.get('observed_trials', 0)):.0f}"
        )
        rows.append(
            f"| {stage.get('label', stage.get('stage'))} "
            f"({stage.get('stage')}) | {conditional:.1%} | {cumulative:.1%} | "
            f"{reached:,.1f} | {drop_off:,.1f} | "
            f"{float(stage.get('confidence') or 0):.3f} | {evidence} |"
        )
    feedback_lines = ["", "### 已观测阶段反馈"]
    if stage_feedback:
        for item in stage_feedback:
            feedback_lines.append(
                f"- {item.get('stage')}: actual "
                f"{float(item.get('actual_rate') or 0):.1%}, predicted "
                f"{float(item.get('predicted_rate') or 0):.1%}, error "
                f"{float(item.get('prediction_error') or 0):+.1%}; "
                f"denominator {float(item.get('denominator_count') or 0):,.1f}; "
                f"source {item.get('source_name') or 'unknown'}"
            )
    else:
        feedback_lines.append(
            "- 尚无真实阶段结果；当前阶段概率属于透明但未校准的模型估计。"
        )
    return "\n".join(
        [
            f"- target stage: {journey.get('target_stage_label') or journey.get('target_stage')}",
            f"- bottleneck: {journey.get('bottleneck_label') or journey.get('bottleneck_stage')}",
            f"- trial stage: {'skipped' if journey.get('trial_skipped') else 'included'}",
            f"- baseline source: {journey.get('baseline_source')}",
            f"- scientific status: {journey.get('scientific_status')}",
            "",
            *rows,
            "",
            "Conditional 是已进入上一阶段者继续前进的概率；Cumulative 是原始目标人群到达该阶段的比例。",
            "免费试用只直接影响 trial；首期优惠影响首次购买，恢复后的正常价格继续影响 renewal 和 retention。",
            *feedback_lines,
        ]
    )


def build_report_markdown(
    title: str,
    cohort: dict[str, Any],
    simulation: dict[str, Any],
    feedback: list[dict[str, Any]] | None = None,
) -> str:
    cohort_result = cohort.get("result", {})
    average_traits = cohort_result.get("average_traits", {})
    confidence = cohort_result.get("confidence_summary", {})
    scenario_profile = simulation.get("scenario_profile", {})
    baseline_profile = simulation.get("baseline_profile", {})
    risk_flags = simulation.get("risk_flags", [])
    key_drivers = simulation.get("key_drivers", [])
    explanation_tree = simulation.get("explanation_tree", {})
    factor_graph = simulation.get("factor_graph", {})
    calibration = simulation.get("calibration", {})
    llm_agent_simulation = simulation.get("llm_agent_simulation", {})
    final_prediction = resolve_final_prediction(simulation)
    behavior_journey = simulation.get("behavior_journey", {})
    journey_feedback = simulation.get("behavior_journey_feedback", [])
    final_simulation = {
        **simulation,
        "acceptance_score": final_prediction["adoption_probability"],
        "adoption_probability": final_prediction["adoption_probability"],
        "estimated_adopters": final_prediction["estimated_adopters"],
        "estimated_resistant": final_prediction["estimated_resistant"],
    }
    region_adjustments = cohort_result.get("region_adjustments", [])
    city_adjustments = cohort_result.get("city_tier_adjustments", [])
    trait_calibration = cohort_result.get("trait_calibration", {})
    joint_trait_model = cohort_result.get("joint_trait_model", {})
    population_basis = cohort_result.get("population_basis", {})

    sections = [
        f"# {title}",
        "## 场景摘要",
        "\n".join(
            [
                simulation.get("scenario", ""),
                "",
                format_scenario_result_summary(scenario_profile),
            ]
        ),
        "## 目标人群",
        "\n".join(
            [
                format_filters_for_report(cohort.get("filters", {})),
                "",
                format_target_group_interpretation(cohort.get("filters", {})),
            ]
        ),
        "## 动态 Baseline",
        format_dynamic_baseline_for_report(baseline_profile),
        "## 真实市场数据快照",
        market_context_for_report(simulation.get("market_context", {})),
        "## 人口统计口径",
        format_population_basis_for_report(population_basis),
        "## 人群规模",
        "\n".join(
            [
                f"- matched agents: {simulation.get('matched_agents', 0)}",
                f"- represented population: {simulation.get('total_weight', 0):,.1f}",
                f"- estimated adopters: {final_prediction['estimated_adopters']:,.1f}",
                f"- estimated resistant: {final_prediction['estimated_resistant']:,.1f}",
                f"- prediction source: {final_prediction['source']}",
                "",
                format_population_result_interpretation(final_simulation),
            ]
        ),
        "## 模拟结果",
        "\n".join(
            [
                f"- final adoption probability: {final_prediction['adoption_probability']}",
                f"- final prediction source: {final_prediction['source']}",
                f"- rule baseline probability: {final_prediction['rule_baseline_probability']}",
                (
                    f"- LLM full residual candidate: {final_prediction.get('llm_probability')}"
                    if final_prediction.get("source") == "llm_baseline_residual"
                    else f"- LLM weighted probability: {final_prediction.get('llm_probability') if final_prediction.get('llm_probability') is not None else 'not run'}"
                ),
                f"- risk flags: {', '.join(risk_flags) if risk_flags else 'none'}",
                "",
                format_simulation_result_interpretation(final_simulation),
            ]
        ),
        "## 多阶段行为旅程",
        format_behavior_journey_for_report(
            behavior_journey,
            journey_feedback,
        ),
        "## LLM 虚拟人模拟",
        format_llm_agent_simulation_for_report(llm_agent_simulation),
        "## 反事实方向检查",
        format_counterfactual_benchmark_for_report(
            simulation.get("counterfactual_benchmark", {})
        ),
        "## 校准应用",
        "\n".join(
            [
                format_calibration_application_for_report(calibration),
                "",
                format_calibration_application_interpretation(calibration),
            ]
        ),
        "## 平均 Traits",
        "\n".join([format_key_values(average_traits), "", format_traits_interpretation(average_traits)]),
        "## Trait 数据校准",
        format_source_trait_calibration_for_report(trait_calibration),
        "## Trait 联合分布",
        format_joint_trait_model_for_report(joint_trait_model),
        "## 可信度",
        "\n".join([format_confidence_for_report(confidence), "", format_confidence_interpretation(confidence)]),
        "## 地区与城市调节",
        "\n".join(
            [
                format_adjustments_for_report(region_adjustments, city_adjustments),
                "",
                format_adjustment_interpretation(region_adjustments, city_adjustments),
            ]
        ),
        "## 场景解析",
        "\n".join([format_key_values(scenario_profile), "", format_scenario_profile_interpretation(scenario_profile)]),
        "## 关键解释",
        "\n".join(f"- {driver}" for driver in key_drivers),
        "## 解释树",
        format_explanation_tree_for_report(explanation_tree),
        "## 因子图贡献",
        format_factor_graph_for_report(factor_graph),
        "## 建议动作",
        build_recommendations(simulation),
        "## 校准反馈",
        format_feedback_for_report(feedback or []),
        "## 当前限制",
        "\n".join(
            [
                "- census 人口数据是真实公开数据；细年龄、教育和收入仍包含规则拆分或代理估计。",
                "- 全国和省级默认使用区县 total；其相对城市 total 的地理覆盖率必须与结果一起查看。",
                "- innovation_adoption、privacy_concern 和 trust_need 已接入 WVS 中国公开聚合代理校准，但不是直接产品行为量表。",
                "- price_sensitivity、risk_aversion 和 social_influence 尚无合格的中国商业可用调查校准，仍是规则估计。",
                "- 当前 trait 联合矩阵是低可信度结构先验，不是中国市场联合调查拟合结果；它用于减少机械相关并增加虚拟人差异。",
                "- 地区和城市等级调节是 MVP 规则，不是外部真实消费或数字化指数校准结果。",
                "- 促销强度、首年有效月均价格与金融市场风险属于可解释规则估计，尚未用真实转化实验校准。",
                "- World Bank WDI 宏观快照属于国家级年度背景数据，不是实时行情、城市级消费数据或产品转化率。",
                "- 金融收益率和产品利率仍只解析场景中明确写出的条件；系统不会验证或保证收益承诺。",
                "- 缺失、过期或许可受限的市场指标不会静默填 0；报告必须结合 market coverage、freshness 和 confidence 阅读。",
                "- 规则与 LLM 模拟都属于模型估计，不应直接作为严肃商业预测结论。",
                "- 多阶段转化先验尚未用真实漏斗数据校准；续费和留存尤其需要明确时间窗口与阶段分母。",
                "- LLM 只对代表性 Agent 样本推理，覆盖率和回退数量必须与结果一起解读。",
                "- 后续应接入可商用的中国消费者调查、产品实验和更多真实反馈继续校准。",
            ]
        ),
    ]
    return "\n\n".join(sections)


def format_population_basis_for_report(population_basis: dict[str, Any]) -> str:
    if not population_basis:
        return "- 未记录人口统计口径；该结果可能来自旧版本 Cohort。"
    warnings = population_basis.get("warnings", [])
    lines = [
        f"- population base version: {population_basis.get('population_base_version_id')}",
        f"- data year: {population_basis.get('data_year')}",
        f"- canonical scope: {population_basis.get('scope_key')}",
        f"- statistical level: {population_basis.get('region_level')}",
        f"- effective urban/rural: {population_basis.get('effective_urban_rural') or 'combined'}",
        f"- census reference population: {float(population_basis.get('reference_population') or 0):,.1f}",
        f"- canonical source population: {float(population_basis.get('canonical_source_population') or 0):,.1f}",
        f"- Agent universe weight: {float(population_basis.get('agent_universe_weight') or 0):,.1f}",
        f"- selected represented population: {float(population_basis.get('selected_population') or 0):,.1f}",
        f"- geography coverage: {float(population_basis.get('geography_coverage') or 0) * 100:.2f}%",
        f"- Agent generation coverage: {float(population_basis.get('agent_generation_coverage') or 0) * 100:.2f}%",
        f"- selection share of Agent universe: {float(population_basis.get('selection_share') or 0) * 100:.2f}%",
        f"- source cells / represented cells: {population_basis.get('source_cell_count', 0)} / {population_basis.get('represented_cell_count', 0)}",
        "- overlap control: city and county layers were not added together",
    ]
    if warnings:
        lines.extend([f"- warning: {warning}" for warning in warnings])
    return "\n".join(lines)


def format_source_trait_calibration_for_report(
    calibration: dict[str, Any],
) -> str:
    version_id = calibration.get("trait_calibration_version_id")
    if not version_id:
        return "- 未应用来源支持的 trait 校准。"
    deltas = calibration.get("trait_delta", {})
    measurement_ids = calibration.get("source_measurement_ids", [])
    lines = [
        f"- calibration version: {version_id}",
        f"- reference year: {calibration.get('reference_year')}",
        f"- source measurements: {', '.join(measurement_ids) if measurement_ids else 'none'}",
        "- method: preserve demographic differences and apply bounded national mean shifts",
    ]
    for trait_name, delta in sorted(deltas.items()):
        lines.append(f"- {trait_name} source delta: {float(delta):+.4f}")
    lines.extend(
        [
            "",
            "结果含义：这些 delta 来自公开调查聚合值与原规则模型全国均值之间的保守收缩。",
            "WVS 指标属于代理变量，因此只提高可追溯性，不等同于已经获得真实产品采用率。",
        ]
    )
    return "\n".join(lines)


def format_joint_trait_model_for_report(model: dict[str, Any]) -> str:
    version_id = model.get("trait_joint_model_version_id")
    if not version_id:
        return "- 未应用联合 trait 分布；该 Cohort 可能来自旧版本 Agent 池。"
    return "\n".join(
        [
            f"- joint model version: {version_id}",
            f"- method: {model.get('method')}",
            f"- evidence level: {model.get('evidence_level')}",
            f"- confidence: {float(model.get('confidence') or 0):.2f}",
            f"- preserved groups: {', '.join(model.get('group_fields', []))}",
            f"- baseline retention: {float(model.get('baseline_retention') or 0):.2f}",
            "",
            "结果含义：同一人口条件下的 Agent 不再共享完全相同的心理组合，"
            "但各人口分组的加权平均 trait 仍被保留。",
            "科学边界：当前相关方向属于透明的保守先验，不能解释为中国消费者的实测相关系数。",
        ]
    )


def format_llm_agent_simulation_for_report(result: dict[str, Any]) -> str:
    if not result:
        return "- 本次只运行了规则 baseline，尚未运行 LLM 虚拟人模拟。"
    result = normalize_llm_agent_simulation_result(result)
    convergence = result.get("convergence", {})
    llm_stability = result.get("llm_stability", {})
    residual_mode = (
        result.get("blend", {}).get("version")
        == LLM_RESIDUAL_BLEND_VERSION
    )
    interval = convergence.get("confidence_interval_95", [])
    interval_text = (
        f"{interval[0]:.1%} to {interval[1]:.1%}"
        if len(interval) == 2
        else "unavailable"
    )
    def factor_summary(item: dict[str, Any], field: str) -> str:
        agents = item.get("agents") or [
            decision
            for decision in result.get("decisions", [])
            if item.get("label") in decision.get(field, [])
        ]
        agent_ids = [str(agent.get("agent_id")) for agent in agents if agent.get("agent_id")]
        source_text = ", ".join(agent_ids) if agent_ids else "source Agent unavailable"
        return f"{item.get('label', '')} ({item.get('share', 0.0):.1%}; Agents: {source_text})"

    lines = [
        f"- model: {result.get('model_name')}",
        f"- sampling method: {result.get('sampling_method', 'legacy_high_weight_sample')}",
        f"- stratified candidate pool: {result.get('candidate_pool_size', 0)} base Agents / {result.get('sampling_strata_available', 0)} available strata",
        f"- selected source Agents / strata: {result.get('source_agents_used', 0)} / {result.get('selected_strata', 0)}",
        f"- candidate-pool coverage: {result.get('candidate_pool_coverage', 0.0):.2%}",
        f"- requested / actual sample: {result.get('requested_sample_size', 0)} / {result.get('actual_sample_size', result.get('completed_decisions', 0))}",
        f"- decisions: {result.get('completed_decisions', 0)} "
        f"(LLM success {result.get('llm_success_count', 0)}, fallback {result.get('fallback_count', 0)})",
        f"- population weight coverage: {result.get('sample_population_coverage', 0.0):.2%}",
        f"- base-Agent count coverage: {result.get('source_agent_count_coverage', 0.0):.2%}",
        f"- Persona-type coverage: {result.get('behavioral_variant_coverage', 0.0):.2%}",
        f"- rule-sampling convergence: {'converged' if convergence.get('is_converged') else 'needs review'} / quality {convergence.get('quality', 'unknown')}",
        f"- repeated stratified estimates: {convergence.get('repeats', 0)} / 95% interval {interval_text} / width {convergence.get('confidence_interval_width', 0.0):.2%}",
        f"- repeated-sample mean vs full-cohort rule delta: {convergence.get('mean_vs_full_cohort_delta', 0.0):+.2%}",
        f"- rule baseline probability: {result.get('rule_baseline_probability', 0.0):.1%}",
        (
            f"- LLM full residual candidate: {result.get('llm_probability', 0.0):.1%}"
            if residual_mode
            else f"- LLM weighted probability: {result.get('llm_probability', 0.0):.1%}"
        ),
        f"- hybrid probability: {result.get('hybrid_probability', 0.0):.1%}",
        (
            f"- effective LLM residual vs sampled Rule: "
            f"{result.get('sample_hybrid_vs_rule_delta', 0.0):+.1%}"
            if residual_mode
            else f"- hybrid vs rule delta: {result.get('hybrid_vs_rule_delta', 0.0):+.1%}"
        ),
        f"- hybrid estimated adopters: {result.get('estimated_adopters', 0.0):,.1f}",
        f"- weighted confidence: {result.get('weighted_confidence', 0.0):.2f}",
        f"- Rule = LLM exact matches: {result.get('rule_llm_identical_count', 0)} / {result.get('rule_llm_compared_count', result.get('completed_decisions', 0))}",
        f"- LLM signal quality: {result.get('llm_signal_quality', 'unknown')}",
        f"- LLM output quality: {result.get('llm_output_quality', 'unknown')} / issue rate {result.get('llm_output_quality_issue_rate', 0.0):.1%}",
        f"- reason quality: {result.get('reason_issue_agent_count', 0)} Agent(s) / {result.get('reason_warning_count', 0)} warning(s)",
        f"- factor quality: {result.get('factor_issue_agent_count', 0)} Agent(s) / {result.get('factor_warning_count', 0)} warning(s)",
        f"- stance coherence: {result.get('coherence_issue_agent_count', 0)} Agent(s) / {result.get('coherence_warning_count', 0)} warning(s)",
        (
            "- stability quality: not evaluated"
            if result.get("stability_assessment") == "unavailable"
            else f"- stability quality: {result.get('stability_issue_agent_count', 0)} Agent(s) require review"
        ),
        (
            f"- residual quality weight: {result.get('blend', {}).get('llm', 0.45):.1%} / "
            f"strategy {result.get('blend', {}).get('version')}"
            if residual_mode
            else f"- Hybrid blend: Rule {result.get('blend', {}).get('deterministic', 0.55):.1%} / "
            f"LLM {result.get('blend', {}).get('llm', 0.45):.1%} / "
            f"strategy {result.get('blend', {}).get('version', 'legacy_fixed_blend')}"
        ),
        f"- LLM repeat stability: {llm_stability.get('quality', 'unavailable')} / repeats {llm_stability.get('repeats', 1)} / weighted probability std {llm_stability.get('weighted_probability_standard_deviation', 0.0):.1%} / label flips {llm_stability.get('label_flip_count', 0)}",
        "- top barriers: "
        + "; ".join(
            factor_summary(item, "barriers")
            for item in result.get("top_barriers", [])[:5]
        ),
        "- top drivers: "
        + "; ".join(
            factor_summary(item, "drivers")
            for item in result.get("top_drivers", [])[:5]
        ),
        "- representative Agent decisions:",
    ]
    if result.get("diversity_warning"):
        lines.append(f"- diversity warning: {result['diversity_warning']}")
    if result.get("independence_warning"):
        lines.append(f"- independence warning: {result['independence_warning']}")
    if result.get("output_quality_warning"):
        lines.append(f"- output quality warning: {result['output_quality_warning']}")
    if llm_stability.get("warning"):
        lines.append(f"- LLM stability warning: {llm_stability['warning']}")
    if convergence.get("warning"):
        lines.append(f"- convergence warning: {convergence['warning']}")
    for item in result.get("decisions", [])[:8]:
        demographics = item.get("demographics", {})
        profile = "/".join(
            str(value)
            for value in (
                demographics.get("age_group"),
                demographics.get("gender"),
                demographics.get("income_band"),
            )
            if value
        )
        llm_signal = (
            f"LLM stance {item.get('llm_stance', 'neutral')} "
            f"({float(item.get('llm_adjustment_level', 0.0)):+.1f}; "
            f"full residual candidate {item.get('llm_probability', 0.0):.1%})"
            if item.get("llm_adjustment_level") is not None
            else f"LLM {item.get('llm_probability', 0.0):.1%} "
            f"({item.get('llm_decision')}, raw {item.get('llm_raw_decision')})"
        )
        lines.append(
            f"  - {item.get('agent_id')} [{item.get('behavioral_variant_label', '未分型')}] ({profile}): final {item.get('final_decision')} / "
            f"rule {item.get('deterministic_probability', 0.0):.1%} / "
            f"{llm_signal} / quality weight {item.get('blend_llm_weight', 0.45):.1%} / "
            f"hybrid {item.get('hybrid_probability', 0.0):.1%}; "
            f"{item.get('final_reason', '')} LLM explanation: {item.get('llm_reason', '')}"
        )
        if item.get("decision_warning"):
            lines.append(f"    - consistency warning: {item['decision_warning']}")
        for warning in item.get("reason_warnings", []):
            lines.append(f"    - reason warning: {warning}")
        for warning in item.get("coherence_warnings", []):
            lines.append(f"    - stance coherence warning: {warning}")
    return "\n".join(lines)


def format_counterfactual_benchmark_for_report(
    benchmark: dict[str, Any],
) -> str:
    if not benchmark:
        return "- 旧版本模拟未记录反事实方向检查。"
    lines = [
        f"- status: {benchmark.get('status', 'unavailable')}",
        f"- passed / total: {benchmark.get('passed_cases', 0)} / {benchmark.get('total_cases', 0)}",
        f"- scope: {benchmark.get('scope', '')}",
    ]
    for item in benchmark.get("cases", []):
        lines.append(
            f"- {item.get('case_id')}: {item.get('changed_field')} "
            f"{item.get('baseline_probability', 0.0):.1%} -> "
            f"{item.get('counterfactual_probability', 0.0):.1%}; "
            f"expected {item.get('expected_direction')}; "
            f"{'pass' if item.get('passed') else 'fail'}"
        )
    if benchmark.get("warning"):
        lines.append(f"- warning: {benchmark['warning']}")
    return "\n".join(lines)


def format_dynamic_baseline_for_report(baseline: dict[str, Any]) -> str:
    if not baseline:
        return "- dynamic baseline unavailable"
    lines = [
        f"- value: {baseline.get('value', 0.0):.1%}",
        f"- confidence: {baseline.get('confidence', 0.0):.2f}",
        f"- version: {baseline.get('version')}",
        f"- baseline model version: {baseline.get('baseline_model_version')}",
        f"- baseline model id: {baseline.get('baseline_model_id')}",
        f"- evidence status: {baseline.get('validation_status', 'unvalidated')}",
        f"- source type: {baseline.get('source_type', 'unknown')}",
        f"- observed trials: {baseline.get('observed_trials', 0):.0f}",
        f"- effective sample size: {baseline.get('effective_sample_size', 0):.1f}",
        f"- evidence records: {baseline.get('evidence_count', 0)}",
        f"- hierarchy fallback used: {baseline.get('fallback_used', False)}",
        f"- product category: {baseline.get('product_category')} / {baseline.get('product_category_label')}",
        f"- target population adjustment: {baseline.get('target_population_adjustment', 0.0):+.1%}",
        f"- historical feedback adjustment: {baseline.get('historical_feedback_adjustment', 0.0):+.1%}",
        f"- feedback records: {baseline.get('feedback_count', 0)}",
        "- components:",
    ]
    for component in baseline.get("components", []):
        lines.append(
            f"  - {component.get('component')}: {component.get('adjustment', 0.0):+.1%}; "
            f"source={component.get('source')}; confidence={component.get('confidence', 0.0):.2f}; "
            f"{component.get('note', '')}"
        )
    lines.extend(
        [
            f"- note: {baseline.get('note', '')}",
            "",
            "结果含义：baseline 是规则模型在计算创新、价格、隐私、风险和信任贡献之前的起点。"
            "它由产品类别、目标人群结构和该 cohort 的历史真实反馈动态组成；"
            "confidence 越低，越应把结果用于假设比较而不是确定性销量预测。",
        ]
    )
    return "\n".join(lines)


def format_feedback_for_report(feedback: list[dict[str, Any]]) -> str:
    if not feedback:
        return "- 暂无真实反馈。当前结果尚未经过实际表现校准。"
    lines = []
    for item in feedback[:5]:
        recommendation = item.get("recommendation", {})
        lines.extend(
            [
                f"- feedback_id: {item['feedback_id']}",
                f"  - predicted adoption rate: {item['predicted_adoption_rate']}",
                f"  - actual adoption rate: {item['actual_adoption_rate']}",
                f"  - prediction error: {item['prediction_error']}",
                f"  - error level: {recommendation.get('error_level')}",
                f"  - direction: {recommendation.get('direction')}",
                f"  - observed flags: {', '.join(item.get('observed_flags', [])) or 'none'}",
            ]
        )
        for rec in recommendation.get("recommendations", []):
            lines.append(f"  - recommendation: {rec}")
    return "\n".join(lines)


def format_calibration_application_for_report(calibration: dict[str, Any]) -> str:
    if not calibration or not calibration.get("is_applied"):
        return "- no prior calibration applied"
    model = calibration.get("model", {})
    baseline = calibration.get("baseline", {})
    calibrated = calibration.get("calibrated", {})
    lines = [
        f"- calibration version: {model.get('calibration_version_id')}",
        f"- source feedback count: {model.get('feedback_count', 0)}",
        f"- average prediction error: {model.get('average_prediction_error', 0.0)}",
        f"- model confidence: {model.get('confidence', 0.0)}",
        f"- trait deltas: {calibration.get('trait_deltas', {})}",
        f"- scenario deltas: {calibration.get('scenario_deltas', {})}",
        f"- behavior delta: {calibration.get('behavior_delta', {})}",
        f"- baseline adoption probability: {baseline.get('adoption_probability')}",
        f"- calibrated adoption probability: {calibrated.get('adoption_probability')}",
        f"- adoption probability delta: {calibration.get('adoption_probability_delta', 0.0)}",
        f"- estimated adopters delta: {calibration.get('estimated_adopters_delta', 0.0)}",
    ]
    return "\n".join(lines)


def format_calibration_application_interpretation(calibration: dict[str, Any]) -> str:
    if not calibration or not calibration.get("is_applied"):
        return "结果含义：该 cohort 还没有历史真实反馈，因此本次模拟使用未校准的规则模型。"
    delta = calibration.get("adoption_probability_delta", 0.0)
    if delta > 0:
        direction = "上调"
    elif delta < 0:
        direction = "下调"
    else:
        direction = "基本不变"
    return (
        "结果含义：系统已把该 cohort 的历史反馈转换为有界校准层，"
        f"本次 adoption probability 相对基线{direction}。"
        "这仍是 MVP 参数覆盖层，不等同于重新训练后的统计模型。"
    )


def format_filters_for_report(filters: dict[str, Any]) -> str:
    if not filters:
        return "- no filters"
    lines = []
    for key, value in filters.items():
        if value in (None, "", [], {}):
            continue
        if key == "traits" and isinstance(value, dict):
            for trait_name, bounds in value.items():
                if not isinstance(bounds, dict):
                    continue
                minimum = bounds.get("gte")
                maximum = bounds.get("lte")
                if minimum not in (None, "") and maximum not in (None, ""):
                    lines.append(f"- {trait_name}: {minimum} to {maximum}")
                elif minimum not in (None, ""):
                    lines.append(f"- {trait_name}: >= {minimum}")
                elif maximum not in (None, ""):
                    lines.append(f"- {trait_name}: <= {maximum}")
            continue
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) if lines else "- no filters"


def format_scenario_result_summary(scenario_profile: dict[str, Any]) -> str:
    price_tier = scenario_profile.get("price_tier", "unknown")
    price_amount = scenario_profile.get("price_amount")
    innovation_fit = scenario_profile.get("innovation_fit", 0)
    privacy_intensity = scenario_profile.get("privacy_intensity", 0)
    trial_available = scenario_profile.get("trial_available", False)
    parts = []
    if price_amount is not None:
        parts.append(f"该场景被识别为 {price_tier} 价格压力，价格约为 {price_amount}。")
    if innovation_fit >= 0.6:
        parts.append("场景与 AI/创新/效率提升高度相关，会更依赖 innovation_adoption。")
    elif innovation_fit > 0:
        parts.append("场景包含一定创新属性，会部分受 innovation_adoption 影响。")
    if privacy_intensity >= 0.6:
        parts.append("场景隐私压力较高，privacy_concern 会显著影响接受度。")
    elif privacy_intensity > 0:
        parts.append("场景包含一定隐私因素，privacy_concern 会形成部分阻力。")
    if trial_available:
        trial_days = scenario_profile.get("trial_days")
        label = f"{trial_days:g} 天" if isinstance(trial_days, (int, float)) else "限时"
        parts.append(f"{label}免费试用会降低首次体验门槛，但不代表长期付费转化。")
    promotion_types = scenario_profile.get("promotion_types", [])
    if promotion_types and promotion_types != ["free_trial"]:
        intro = scenario_profile.get("introductory_price_amount")
        regular = scenario_profile.get("regular_monthly_price")
        effective = scenario_profile.get("effective_first_year_monthly_price")
        parts.append(
            f"促销类型为 {', '.join(promotion_types)}；"
            f"首期价格为 {intro if intro is not None else '未明确'}，"
            f"恢复后月均价格为 {regular if regular is not None else '未明确'}，"
            f"首年有效月均价格为 {effective if effective is not None else '未明确'}。"
        )
    if scenario_profile.get("financial_context_active"):
        parts.append(
            f"金融产品类型为 {scenario_profile.get('financial_product_type', 'generic_finance')}；"
            f"市场风险={scenario_profile.get('financial_market_risk', 0.0)}，"
            f"流动性约束={scenario_profile.get('liquidity_constraint', 0.0)}，"
            f"杠杆强度={scenario_profile.get('leverage_intensity', 0.0)}，"
            f"金融保障={scenario_profile.get('financial_assurance', 0.0)}。"
        )
    if not parts:
        parts.append("场景没有触发明显的价格、隐私或创新压力，结果主要由目标人群基础 traits 决定。")
    return "结果含义：" + "".join(parts)


def format_target_group_interpretation(filters: dict[str, Any]) -> str:
    active = [key for key, value in filters.items() if value not in (None, "", [], {})]
    if not active:
        return "结果含义：这是一个宽泛人群，没有强筛选条件，适合观察总体基线。"
    return (
        "结果含义：这些筛选条件定义了本次模拟的目标人群边界。"
        "条件越多，人群越精准，但 matched agents 和 represented population 通常会下降。"
    )


def format_population_result_interpretation(simulation: dict[str, Any]) -> str:
    total_weight = simulation.get("total_weight", 0.0)
    adopters = simulation.get("estimated_adopters", 0.0)
    probability = simulation.get("adoption_probability", 0.0)
    matched_agents = simulation.get("matched_agents", 0)
    if total_weight <= 0:
        return "结果含义：没有代表人口，因此本次模拟不具备解释意义。"
    return (
        f"结果含义：{matched_agents} 个 synthetic agents 代表约 {total_weight:,.1f} 个现实人口。"
        f"在当前场景下，模型估计约 {probability:.1%} 的代表人口可能接受，"
        f"对应约 {adopters:,.1f} 个潜在采用者。"
    )


def format_simulation_result_interpretation(simulation: dict[str, Any]) -> str:
    score = simulation.get("acceptance_score", 0.0)
    flags = simulation.get("risk_flags", [])
    if score >= 0.7:
        level = "高接受度"
        meaning = "该人群对场景较友好，适合优先试点或早期投放。"
    elif score >= 0.55:
        level = "中等偏高接受度"
        meaning = "该人群有一定接受基础，但仍需要处理价格、隐私或信任等阻力。"
    elif score >= 0.4:
        level = "中等偏低接受度"
        meaning = "该人群存在明显阻力，建议先优化场景设计或降低门槛。"
    else:
        level = "低接受度"
        meaning = "该人群当前不适合作为主要投放对象。"
    flag_text = f"主要风险标签为 {', '.join(flags)}。" if flags else "没有明显风险标签。"
    return f"结果含义：acceptance score={score}，属于{level}。{meaning}{flag_text}"


def format_traits_interpretation(traits: dict[str, float]) -> str:
    if not traits:
        return "结果含义：没有可解释 traits。"
    messages = []
    if traits.get("innovation_adoption", 0) >= 0.65:
        messages.append("创新接受度较高，适合测试 AI、新工具和效率型产品。")
    elif traits.get("innovation_adoption", 0) < 0.5:
        messages.append("创新接受度偏低，新产品需要更强教育和信任建设。")
    if traits.get("price_sensitivity", 0) >= 0.6:
        messages.append("价格敏感度较高，付费场景容易受到价格阻力影响。")
    elif traits.get("price_sensitivity", 0) < 0.5:
        messages.append("价格敏感度较低，对中低价付费场景相对友好。")
    if traits.get("privacy_concern", 0) >= 0.6:
        messages.append("隐私担忧较高，涉及数据上传、实名或定位时需要强化解释。")
    if traits.get("trust_need", 0) >= 0.6:
        messages.append("信任需求较高，需要品牌背书、认证或透明机制。")
    if not messages:
        messages.append("该人群 traits 没有明显极端项，行为反应更依赖具体场景。")
    return "结果含义：" + "".join(messages)


def format_confidence_interpretation(confidence: dict[str, Any]) -> str:
    overall = confidence.get("overall", 0) if confidence else 0
    if overall >= 0.7:
        level = "较高"
        meaning = "结果可以作为较强参考。"
    elif overall >= 0.45:
        level = "中等"
        meaning = "结果适合作为方向性判断，但仍建议用真实反馈校准。"
    else:
        level = "低到中等"
        meaning = "结果主要用于原型推演和假设比较，不应作为最终预测。"
    return f"结果含义：整体可信度为 {overall}，属于{level}可信度。{meaning}"


def format_adjustment_interpretation(
    region_adjustments: list[dict[str, Any]],
    city_adjustments: list[dict[str, Any]],
) -> str:
    if not region_adjustments and not city_adjustments:
        return "结果含义：没有额外地区或城市等级调节，traits 主要来自基础人口规则。"
    return (
        "结果含义：地区和城市等级调节会改变目标人群的创新接受度、价格敏感度、"
        "隐私担忧和社会影响力。因此同样的人口条件在不同省份或城市可能得到不同 acceptance score。"
    )


def format_scenario_profile_interpretation(profile: dict[str, Any]) -> str:
    price = profile.get("price_intensity", 0)
    privacy = profile.get("privacy_intensity", 0)
    innovation = profile.get("innovation_fit", 0)
    trial = profile.get("trial_strength", 0)
    messages = []
    if price >= 0.7:
        messages.append("价格压力较高，会放大 price_sensitivity 的负面影响。")
    elif price > 0:
        messages.append("价格压力存在但不极端，会对付费意愿产生一定影响。")
    if privacy >= 0.6:
        messages.append("隐私压力较高，会放大 privacy_concern 的阻力。")
    elif privacy > 0:
        messages.append("隐私压力存在，需要在产品说明中处理数据使用问题。")
    if innovation >= 0.6:
        messages.append("创新匹配度较高，会放大 innovation_adoption 的正面影响。")
    elif innovation > 0:
        messages.append("场景有一定创新属性，会轻微受创新接受度影响。")
    if trial > 0:
        messages.append("免费试用会提高首次尝试概率，但正式付费仍受价格和产品价值影响。")
    promotion = profile.get("promotion_strength", 0)
    if promotion > 0 and profile.get("promotion_types") != ["free_trial"]:
        messages.append(
            "促销会提高首期尝试概率；长期价格压力仍按恢复后的常规月均价格计算，"
            "首期优惠不会被当作永久价格。"
        )
    if profile.get("financial_context_active"):
        market_risk = profile.get("financial_market_risk", 0)
        liquidity = profile.get("liquidity_constraint", 0)
        leverage = profile.get("leverage_intensity", 0)
        assurance = profile.get("financial_assurance", 0)
        if market_risk > 0:
            messages.append("金融市场风险会放大 risk_aversion 的负面影响。")
        if liquidity > 0:
            messages.append("流动性约束会降低需要灵活取用资金的人群接受度。")
        if leverage > 0:
            messages.append("杠杆会额外放大风险规避阻力。")
        if assurance > 0:
            messages.append("持牌、监管、托管或本金保障会缓解信任和风险门槛。")
        if profile.get("expected_annual_return_pct") is not None:
            messages.append(
                "预期收益率仅作为场景声明传给 LLM 和报告，不被视为已验证收益或实时市场数据。"
            )
    if not messages:
        messages.append("场景压力较弱，模拟结果主要来自人群基础 traits。")
    return "结果含义：" + "".join(messages)


def format_key_values(values: dict[str, Any]) -> str:
    if not values:
        return "- none"
    return "\n".join(f"- {key}: {value}" for key, value in values.items())


def format_confidence_for_report(confidence: dict[str, Any]) -> str:
    if not confidence:
        return "- confidence unavailable"
    lines = [f"- overall: {confidence.get('overall', 0)}"]
    by_trait = confidence.get("by_trait", {})
    for trait_name, value in by_trait.items():
        lines.append(f"- {trait_name}: {value}")
    note = confidence.get("note")
    if note:
        lines.append(f"- note: {note}")
    return "\n".join(lines)


def format_adjustments_for_report(
    region_adjustments: list[dict[str, Any]],
    city_adjustments: list[dict[str, Any]],
) -> str:
    lines = []
    for item in region_adjustments[:8]:
        lines.append(
            f"- region {item.get('region_name')}: {item.get('adjustment')} "
            f"(confidence {item.get('confidence')})"
        )
    for item in city_adjustments[:8]:
        lines.append(
            f"- city {item.get('city_name')} / {item.get('city_tier')}: "
            f"{item.get('adjustment')} (confidence {item.get('confidence')})"
        )
    return "\n".join(lines) if lines else "- no custom adjustments"


def format_explanation_tree_for_report(tree: dict[str, Any]) -> str:
    if not tree:
        return "- no explanation tree"
    lines = [f"- root: {tree.get('root', 'unknown')}"]
    for child in tree.get("children", []):
        lines.append(f"- {child.get('factor')}:")
        for evidence in child.get("evidence", []):
            lines.append(f"  - {evidence}")
    return "\n".join(lines)


def format_factor_graph_for_report(graph: dict[str, Any]) -> str:
    if not graph:
        return "- no factor graph snapshot"
    summary = graph.get("summary", {})
    lines = [
        f"- graph id: {graph.get('graph_id')}",
        f"- nodes / edges: {summary.get('node_count', 0)} / {summary.get('edge_count', 0)}",
        f"- positive contribution: {summary.get('positive_contribution', 0.0):+.4f}",
        f"- negative contribution: {summary.get('negative_contribution', 0.0):+.4f}",
        "- 主要贡献路径：",
    ]
    node_labels = {node.get("node_id"): node.get("label") for node in graph.get("nodes", [])}
    for edge in graph.get("top_contributors", []):
        label = node_labels.get(edge.get("source_node_id"), edge.get("source_node_id"))
        lines.append(
            f"  - {label} -> 预测接受概率: {edge.get('contribution', 0.0):+.4f} "
            f"({edge.get('explanation', '')})"
        )
    lines.append("- 注：地区与城市调节已进入 traits，图中以证据边展示并避免重复计分。")
    return "\n".join(lines)


def build_recommendations(simulation: dict[str, Any]) -> str:
    flags = set(simulation.get("risk_flags", []))
    recommendations = []
    if "price_resistance" in flags or "high_price_pressure" in flags:
        recommendations.append("提供低价试用、分层定价或首月优惠，降低价格阻力。")
    if "privacy_resistance" in flags:
        recommendations.append("强化隐私说明、最小化数据收集，并提供清晰的数据使用解释。")
    if "trust_barrier" in flags:
        recommendations.append("增加认证、第三方背书、用户案例和透明解释。")
    if "innovation_tailwind" in flags:
        recommendations.append("优先投放给早期尝鲜人群，突出效率提升和新技术价值。")
    if not recommendations:
        recommendations.append("先做小规模 A/B 测试，用真实反馈校准 traits 和场景权重。")
    return "\n".join(f"- {item}" for item in recommendations)


def build_population_context(
    user_message: str,
    database_file: Path = DATABASE_FILE,
    limit: int = 8,
) -> tuple[str, list[dict[str, str]]]:
    if not database_file.exists():
        return "", []

    connection = get_connection(database_file)
    init_database(connection)
    try:
        region_terms = extract_region_terms(user_message, connection)
        if not region_terms and not looks_like_population_query(user_message):
            return "", []

        rows = query_population_rows(connection, region_terms, limit)
        agent_rows = query_agent_rows(connection, region_terms, limit=5)
    finally:
        connection.close()

    if not rows and not agent_rows:
        return "人口数据库中没有找到匹配记录。", []

    parts = ["人口数据库查询结果："]
    for row in rows:
        name = row["county"] or row["city"] or row["province"] or row["country"]
        parts.append(
            (
                f"- {row['year']}年 {name}（{row['urban_rural']}，{row['region_level']}）"
                f"人口 {int(row['population'])}，"
                f"户均人口 {row['household_size'] if row['household_size'] is not None else '未知'}，"
                f"男女性别比 {row['male_female_ratio'] if row['male_female_ratio'] is not None else '未知'}，"
                f"0-14岁 {row['age_0_14_pct'] if row['age_0_14_pct'] is not None else '未知'}%，"
                f"15-59岁 {row['age_15_59_pct'] if row['age_15_59_pct'] is not None else '未知'}%，"
                f"60岁以上 {row['age_60_pct'] if row['age_60_pct'] is not None else '未知'}%。"
            )
        )

    if agent_rows:
        total_weight = sum(row["weight"] for row in agent_rows)
        parts.append(f"匹配 synthetic agents 示例 {len(agent_rows)} 个，示例合计权重 {total_weight:.1f}。")
        for row in agent_rows[:3]:
            traits = json.loads(row["traits_json"])
            name = row["county"] or row["city"] or row["province"]
            parts.append(
                (
                    f"- agent {row['agent_id']}：{name}，{row['age_group']}，"
                    f"{row['gender']}，{row['urban_rural']}，{row['education_level']}教育，"
                    f"{row['income_band']}收入，权重 {row['weight']:.1f}，"
                    f"价格敏感 {traits['price_sensitivity']}，创新接受度 {traits['innovation_adoption']}。"
                )
            )

    sources = [
        {
            "chunk_id": "population-db",
            "source_file": str(database_file),
            "preview": "SQLite population_cells / synthetic_agents query",
        }
    ]
    return "\n".join(parts), sources


def looks_like_population_query(user_message: str) -> bool:
    keywords = (
        "人口",
        "普查",
        "城市",
        "区县",
        "省",
        "年龄",
        "性别",
        "男性",
        "女性",
        "agent",
        "synthetic",
        "人群",
        "权重",
    )
    return any(keyword in user_message for keyword in keywords)


def extract_region_terms(user_message: str, connection: sqlite3.Connection) -> list[str]:
    if not looks_like_population_query(user_message):
        return []
    rows = connection.execute(
        """
        SELECT DISTINCT province AS name FROM population_cells WHERE province IS NOT NULL
        UNION
        SELECT DISTINCT city AS name FROM population_cells WHERE city IS NOT NULL
        UNION
        SELECT DISTINCT county AS name FROM population_cells WHERE county IS NOT NULL
        """
    ).fetchall()
    matches = [row["name"] for row in rows if row["name"] and row["name"] in user_message]
    return matches[:6]


def query_population_rows(
    connection: sqlite3.Connection,
    region_terms: list[str],
    limit: int = 8,
) -> list[sqlite3.Row]:
    params: list[Any] = []
    where = "WHERE year = 2020"
    if region_terms:
        clauses = []
        for term in region_terms:
            like = f"%{term}%"
            clauses.append("(province LIKE ? OR city LIKE ? OR county LIKE ?)")
            params.extend([like, like, like])
        where += " AND (" + " OR ".join(clauses) + ")"
    else:
        where += " AND region_level = 'city' AND urban_rural = 'total'"

    return connection.execute(
        f"""
        SELECT * FROM population_cells
        {where}
        ORDER BY population DESC
        LIMIT ?
        """,
        [*params, limit],
    ).fetchall()


def query_agent_rows(
    connection: sqlite3.Connection,
    region_terms: list[str],
    limit: int = 5,
) -> list[sqlite3.Row]:
    params: list[Any] = []
    where = "WHERE year = 2020"
    if region_terms:
        clauses = []
        for term in region_terms:
            like = f"%{term}%"
            clauses.append("(province LIKE ? OR city LIKE ? OR county LIKE ?)")
            params.extend([like, like, like])
        where += " AND (" + " OR ".join(clauses) + ")"

    return connection.execute(
        f"""
        SELECT * FROM synthetic_agents
        {where}
        ORDER BY weight DESC
        LIMIT ?
        """,
        [*params, limit],
    ).fetchall()
