from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_SCHEMA_PATH = Path(__file__).with_name("schema.yaml")


class EntityNode(BaseModel):
    entity_id: str = Field(min_length=1)
    entity_type: Literal["Company", "UnlistedEntity"]
    entity_name: str = Field(min_length=1)
    stock_code: str | None = None
    market: str | None = None
    is_delisted: bool = False
    induty_code: str | None = None
    industry_name: str | None = None


class PersonNode(BaseModel):
    person_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    masked_name: str = Field(min_length=1)


class EquityHoldingNode(BaseModel):
    holding_id: str = Field(min_length=1)
    holder_entity_id: str = Field(min_length=1)
    target_entity_id: str = Field(min_length=1)
    stake_pct: float = Field(ge=0.0, le=100.0)
    relation_type: str = Field(min_length=1)
    rcept_no: str = Field(pattern=r"^\d{14}$")
    match_stage: Literal["OFFICIAL_ID", "EXACT", "NORMALIZED", "CROSS_ALIAS", "MANUAL_REVIEW", "UNLISTED_FALLBACK"]
    valid_from: date
    valid_to: date | None = None
    control_status: Literal["CONFIRMED_CONTROL", "EQUITY_ONLY"] | None = None
    control_evidence: str | None = None
    investment_purpose: str | None = None
    stock_kind: str | None = None
    book_value_krw: int | None = None
    investee_total_assets_krw: int | None = None
    investee_net_income_krw: int | None = None

    @model_validator(mode="after")
    def _check_dates(self) -> "EquityHoldingNode":
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError(f"valid_to({self.valid_to}) < valid_from({self.valid_from})")
        return self


class ExecutiveTenureEdge(BaseModel):
    person_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    entity_id: str = Field(min_length=1)
    role_title: str = ""
    is_registered: bool = True
    rcept_no: str = Field(pattern=r"^\d{14}$")
    valid_from: date
    valid_to: date | None = None

    @model_validator(mode="after")
    def _check_dates(self) -> "ExecutiveTenureEdge":
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError(f"valid_to({self.valid_to}) < valid_from({self.valid_from})")
        return self


class DisclosureEventNode(BaseModel):
    rcept_no: str = Field(pattern=r"^\d{14}$")
    entity_id: str = Field(min_length=1)
    event_code: str = Field(min_length=1)
    disclosed_date: date
    report_nm: str = Field(min_length=1)
    metric_value: float | None = None


class CreditContractNode(BaseModel):
    """거래 당사자, 공시 공개일, 유효기간을 가진 신용 관련 계약."""

    contract_id: str = Field(min_length=1)
    contract_key: str = Field(min_length=1)
    contract_type: Literal["DEBT_GUARANTEE", "MONEY_LOAN", "COLLATERAL"]
    provider_entity_id: str = Field(min_length=1)  # 보증인 또는 대여자
    provider_raw_name: str = ""
    counterparty_entity_id: str = Field(min_length=1)  # 채무자 또는 차입자
    counterparty_raw_name: str = ""
    counterparty_relation: str | None = None  # 공시 본문의 회사와의 관계
    creditor_name: str | None = None  # 채무보증 시 채권자(은행/금융기관 등)
    amount_krw: int | None = None  # 보증액 또는 대여 약정 한도(원)
    equity_ratio_pct: float | None = None  # 자기자본 대비 비율(%)
    valid_from: date  # 계약 효력 시작일
    valid_to: date | None = None  # 계약 만기일(또는 정정 조기종료일)
    disclosed_from: date  # 시장에 이 계약 버전이 최초 공개된 날
    disclosed_to: date | None = None  # 후속 정정공시 공개 전날(정정 시 이전 버전 종료)
    rcept_no: str = Field(pattern=r"^\d{14}$")
    filing_corp_id: str = Field(min_length=1)  # 실제 공시 제출 법인(자회사 주요경영사항 감사)
    is_amendment: bool = False
    amended_orig_date: date | None = None
    match_stage: Literal["OFFICIAL_ID", "EXACT", "NORMALIZED", "CROSS_ALIAS", "MANUAL_REVIEW", "UNLISTED_FALLBACK", "DISCLOSED_NAME"]
    parse_status: Literal["OK", "NEEDS_REVIEW"] = "OK"

    @model_validator(mode="after")
    def _check_dates(self) -> "CreditContractNode":
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError(f"valid_to({self.valid_to}) < valid_from({self.valid_from})")
        if self.disclosed_to is not None and self.disclosed_to < self.disclosed_from:
            raise ValueError(f"disclosed_to({self.disclosed_to}) < disclosed_from({self.disclosed_from})")
        return self


class CollateralContractNode(CreditContractNode):
    provider: EntityNode
    debtor: EntityNode
    amount_label: Literal["담보설정금액", "담보금액"]
    collateral_limit_krw: int | None = Field(default=None, ge=0)
    asset: str = ""
    starts_on: date | None = None
    period_text: str = ""


class SupplyContractNode(BaseModel):
    contract_key: str
    rcept_no: str = Field(pattern=r"^\d{14}$")
    supplier: EntityNode
    buyer: EntityNode
    item: str = ""
    amount_krw: int | None = Field(default=None, ge=0)
    match_stage: Literal["OFFICIAL_ID", "EXACT", "NORMALIZED", "CROSS_ALIAS", "DISCLOSED_NAME"]
    valid_from: date
    valid_to: date | None = None
    disclosed_from: date
    disclosed_to: date | None = None

    def active_on(self, as_of: date) -> bool:
        return (
            self.disclosed_from <= as_of
            and (self.disclosed_to is None or as_of <= self.disclosed_to)
            and self.valid_from <= as_of
            and (self.valid_to is None or as_of <= self.valid_to)
        )


def load_ontology_schema(path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_cypher_constraints(schema: dict[str, Any] | None = None) -> list[str]:
    schema = schema or load_ontology_schema()
    stmts: list[str] = []
    for label, spec in schema["nodes"].items():
        key = spec["key"]
        stmts.append(
            f"CREATE CONSTRAINT {label.lower()}_{key}_uniq IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        )
    stmts.append(
        "CREATE INDEX equity_holding_pit_idx IF NOT EXISTS "
        "FOR (h:EquityHolding) ON (h.valid_from, h.valid_to)"
    )
    stmts.append(
        "CREATE INDEX disclosure_date_idx IF NOT EXISTS "
        "FOR (d:DisclosureEvent) ON (d.disclosed_date)"
    )
    return stmts


def render_agent_schema_prompt(schema: dict[str, Any] | None = None) -> str:
    schema = schema or load_ontology_schema()
    lines = ["[Domain Ontology Schema]"]
    for label, spec in schema["nodes"].items():
        req = ", ".join(spec["required"])
        lines.append(f"- Node :{label} (key={spec['key']}, required=[{req}]): {spec['description']}")
    for rel, spec in schema["relationships"].items():
        src = "|".join(spec["from"])
        dst = "|".join(spec["to"])
        props = ", ".join(spec["properties"])
        lines.append(f"- Edge ({src})-[:{rel} {{{props}}}]->({dst})")
    rules = schema["rules"]
    lines.append(f"- Point-in-Time Rule: {rules['point_in_time_filter']}")
    lines.append(
        f"- Signal Thresholds: stake_pct >= {rules['min_stake_pct_for_signal']}%, "
        f"sample_count >= {rules['min_sample_size']}"
    )
    return "\n".join(lines)
