"""Shared schemas for the debit order LangGraph pipeline.

The graph passes a dict-shaped state between nodes, while every structured
payload produced by parsing or LLM calls is validated with Pydantic first.
"""

from enum import StrEnum
from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field


Frequency = Literal["monthly", "weekly", "once-off"]


class MerchantCategory(StrEnum):
    """Stable category values allowed in merchant enrichment output."""

    INSURANCE = "insurance"
    STREAMING = "streaming"
    BANKING = "banking"
    RETAIL = "retail"
    GYM = "gym"
    VEHICLE = "vehicle"
    UTILITY = "utility"
    TELECOMS = "telecoms"
    LOAN = "loan"
    OTHER = "other"


class StrictBaseModel(BaseModel):
    """Base model that rejects schema drift from LLM responses."""

    model_config = ConfigDict(extra="forbid")


# --- Shared input and extraction models ---

class CustomerProfile(StrictBaseModel):
    account_holder_name: str = Field(
        default="",
        description="Account holder name if safely available from fake/test data.",
    )
    bank_name: str = Field(
        default="",
        description="Bank name shown on the statement or supplied by the user.",
    )
    account_number_suffix: str = Field(
        default="",
        description="Last few digits of the account number only, never the full account number.",
    )
    branch_code: str = Field(
        default="",
        description="Branch code or universal branch code if available.",
    )


class TransactionEvidence(StrictBaseModel):
    date: str = Field(description="Transaction date as printed or normalised from the statement.")
    description: str = Field(description="Original transaction description from the statement.")
    amount: float = Field(gt=0, description="Transaction amount as a positive debit amount.")


class ExtractedDebitOrder(StrictBaseModel):
    merchant_raw: str = Field(description="Exact merchant text from the statement.")
    amount: float = Field(gt=0, description="Recurring debit amount as a positive number.")
    frequency: Frequency = Field(description="Recurring pattern inferred from evidence.")
    evidence: list[TransactionEvidence] = Field(
        default_factory=list,
        description="Example transaction lines supporting this recurring debit order.",
    )


class ExtractionResult(StrictBaseModel):
    debit_orders: list[ExtractedDebitOrder] = Field(default_factory=list)
    extraction_notes: str = Field(
        default="",
        description="Notes about ambiguity, skipped records, or extraction confidence.",
    )


# --- Merchant enrichment models ---

class MerchantEnrichment(StrictBaseModel):
    merchant_raw: str = Field(description="Merchant text from the extracted debit order.")
    company_name: str = Field(description="Full recognisable company name.")
    category: MerchantCategory = Field(description="Strict merchant category.")
    confidence: float = Field(
        ge=0,
        le=1,
        description="Confidence score for company identification and categorisation.",
    )
    contact_email: str = Field(
        default="",
        description="Debit order change email address if known; empty if unknown.",
    )


class EnrichmentResult(StrictBaseModel):
    enriched_merchants: list[MerchantEnrichment] = Field(default_factory=list)
    enrichment_notes: str = Field(
        default="",
        description="Notes about ambiguous merchant matches or missing contact details.",
    )


# --- Email generation and final output models ---

class EnrichedDebitOrder(StrictBaseModel):
    merchant_raw: str
    amount: float = Field(gt=0)
    frequency: Frequency
    evidence: list[TransactionEvidence] = Field(default_factory=list)
    company_name: str
    category: MerchantCategory
    confidence: float = Field(ge=0, le=1)
    contact_email: str = ""


class EmailDraft(StrictBaseModel):
    merchant_raw: str = Field(description="Merchant text from the statement.")
    company_name: str = Field(description="Company the email is addressed to.")
    recipient_email: str = Field(
        default="",
        description="Recipient email if known; empty when the user must fill it in.",
    )
    subject: str = Field(description="Draft email subject line.")
    body: str = Field(description="Draft email body.")
    missing_info: list[str] = Field(
        default_factory=list,
        description="Information the user must fill in before sending.",
    )


class EmailDraftResult(StrictBaseModel):
    draft_emails: list[EmailDraft] = Field(default_factory=list)
    generation_notes: str = Field(
        default="",
        description="Notes about missing recipient details or assumptions in generated drafts.",
    )


class PipelineMetadata(StrictBaseModel):
    source_pdf: str = Field(description="Path to the processed PDF statement.")
    debit_order_count: int = Field(ge=0, description="Number of debit orders in final output.")
    email_count: int = Field(ge=0, description="Number of generated email drafts.")


class PipelineOutput(StrictBaseModel):
    """Final JSON payload returned after the full graph has completed."""

    customer_profile: CustomerProfile = Field(default_factory=CustomerProfile)
    debit_orders: list[EnrichedDebitOrder] = Field(default_factory=list)
    draft_emails: list[EmailDraft] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    metadata: PipelineMetadata


class GraphState(TypedDict):
    """LangGraph state shared by all nodes.

    Nodes read this state and return a new state. Conditional edges in
    `graph.py` will later inspect fields like `errors` and `extracted_orders`
    to decide whether the pipeline should continue or exit early.
    """

    pdf_path: str
    customer_profile: NotRequired[dict[str, Any]]
    raw_text: str
    extracted_orders: list[dict[str, Any]]
    enriched_orders: list[dict[str, Any]]
    email_drafts: list[dict[str, Any]]
    output: dict[str, Any]
    errors: list[str]
