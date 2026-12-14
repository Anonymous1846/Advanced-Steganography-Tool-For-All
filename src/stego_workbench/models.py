"""Pydantic v2 domain models shared across stego_workbench modules."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SeverityLevel = Literal["info", "low", "medium", "high", "critical"]
RiskLevel = Literal["none", "low", "medium", "high", "critical"]
VerdictLevel = Literal["clean", "suspicious", "likely_stego"]
EmbedStrategy = Literal["sequential", "prng"]
PayloadMode = Literal["plaintext", "compressed", "encrypted"]
AeadCipher = Literal["aes-256-gcm", "chacha20-poly1305"]
ChannelName = Literal["R", "G", "B", "A"]


class Finding(BaseModel):
    """Single steganalysis observation produced by an analyzer."""

    model_config = ConfigDict(extra="forbid")

    analyzer: str = Field(min_length=1)
    title: str = Field(min_length=1)
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    description: str = Field(min_length=1)
    evidence: dict[str, Any] = Field(default_factory=dict)


class RiskReport(BaseModel):
    """Aggregated Blue Team steganalysis report for a carrier file."""

    model_config = ConfigDict(extra="forbid")

    carrier_path: str = Field(min_length=1)
    carrier_format: str = Field(min_length=1)
    file_size_bytes: int = Field(ge=0)
    dimensions: tuple[int, int] | None = None
    overall_risk: RiskLevel
    risk_score: float = Field(ge=0.0, le=100.0)
    verdict: VerdictLevel = "clean"
    threshold: float = Field(default=65.0, ge=0.0, le=100.0)
    findings: list[Finding] = Field(default_factory=list)
    error: str | None = None


class DefendBatchReport(BaseModel):
    """Batch Blue Team triage summary across one or more carrier files."""

    model_config = ConfigDict(extra="forbid")

    target_path: str = Field(min_length=1)
    threshold: float = Field(default=65.0, ge=0.0, le=100.0)
    files_scanned: int = Field(ge=0)
    flagged_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    reports: list[RiskReport] = Field(default_factory=list)


class BenchmarkScenario(BaseModel):
    """Detection benchmark metrics for one embedding strategy and target bpp."""

    model_config = ConfigDict(extra="forbid")

    strategy: EmbedStrategy
    target_bpp: float = Field(gt=0.0)
    sample_count: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    tpr: float = Field(ge=0.0, le=1.0)
    mean_risk_score: float = Field(ge=0.0, le=100.0)


class BenchmarkReport(BaseModel):
    """End-to-end TPR/FPR benchmark evaluation report."""

    model_config = ConfigDict(extra="forbid")

    cover_dir: str = Field(min_length=1)
    cover_count: int = Field(ge=0)
    threshold: float = Field(default=65.0, ge=0.0, le=100.0)
    false_positives: int = Field(ge=0)
    fpr: float = Field(ge=0.0, le=1.0)
    mean_cover_risk_score: float = Field(ge=0.0, le=100.0)
    scenarios: list[BenchmarkScenario] = Field(default_factory=list)


class CtfCandidate(BaseModel):
    """Candidate hidden artifact discovered during CTF extraction/inspection."""

    model_config = ConfigDict(
        extra="forbid",
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )

    source: str = Field(min_length=1)
    channel: str | None = None
    bit_plane: int | None = Field(default=None, ge=0, le=7)
    confidence: float = Field(ge=0.0, le=1.0)
    preview: str
    raw_bytes: bytes | None = None
    notes: str = ""


class CtfScanReport(BaseModel):
    """Structured CTF scan output combining Tier 1 and Tier 2 findings."""

    model_config = ConfigDict(
        extra="forbid",
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )

    carrier_path: str = Field(min_length=1)
    carrier_format: str = Field(min_length=1)
    file_size_bytes: int = Field(ge=0)
    dimensions: tuple[int, int] | None = None
    total_candidates: int = Field(ge=0)
    candidates: list[CtfCandidate] = Field(default_factory=list)
    carved_files: list[str] = Field(default_factory=list)
    bitplane_files: list[str] = Field(default_factory=list)


class CrackResult(BaseModel):
    """Result of an AEAD wordlist cracking attempt across CTF byte streams."""

    model_config = ConfigDict(
        extra="forbid",
        ser_json_bytes="base64",
        val_json_bytes="base64",
    )

    matched: bool
    passphrase: str | None = None
    cipher: AeadCipher
    source: str | None = None
    plaintext: bytes | None = None
    preview: str = ""
    attempts: int = Field(default=0, ge=0)


class EmbedConfig(BaseModel):
    """Validated configuration for controlled spatial LSB embedding and extraction."""

    model_config = ConfigDict(extra="forbid")

    strategy: EmbedStrategy = "sequential"
    payload_mode: PayloadMode = "plaintext"
    cipher: AeadCipher = "aes-256-gcm"
    bpp: int = Field(default=1, ge=1, le=4)
    channels: tuple[ChannelName, ...] = ("R", "G", "B")
    passphrase: str | None = Field(default=None, repr=False)

    @field_validator("channels")
    @classmethod
    def _validate_channels(cls, value: tuple[ChannelName, ...]) -> tuple[ChannelName, ...]:
        if not value:
            raise ValueError("channels must contain at least one channel")
        if len(set(value)) != len(value):
            raise ValueError("channels must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _validate_passphrase_requirement(self) -> "EmbedConfig":
        needs_passphrase = self.strategy == "prng" or self.payload_mode == "encrypted"
        if needs_passphrase and not self.passphrase:
            raise ValueError(
                "passphrase is required when strategy='prng' or payload_mode='encrypted'"
            )
        return self
