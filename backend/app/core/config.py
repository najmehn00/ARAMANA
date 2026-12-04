import os
import secrets
from pydantic import BaseModel, Field, field_validator


class SecurityConfig(BaseModel):
    """Security and JWT configuration with strict validation."""
    secret_key: str = Field(
        default_factory=lambda: os.getenv("SECRET_KEY", ""),
        validate_default=True,
    )
    algorithm: str = "HS256"
    access_token_expire_minutes: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
    environment: str = os.getenv("ENVIRONMENT", "development")

    @field_validator("secret_key")
    @classmethod
    def validate_secret_key(cls, v: str) -> str:
        env = os.getenv("ENVIRONMENT", "development").lower()
        if not v:
            if env == "production":
                raise ValueError("CRITICAL: SECRET_KEY environment variable must be set in production!")
            return secrets.token_urlsafe(32)
        if len(v) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters long for HS256 security.")
        return v


class FraudEngineConfig(BaseModel):
    """Configurable thresholds for the hybrid fraud & anomaly detection engine."""
    hhi_threshold: float = float(os.getenv("FRAUD_HHI_THRESHOLD", "0.42"))
    top_share_threshold: float = float(os.getenv("FRAUD_TOP_SHARE_THRESHOLD", "0.55"))
    min_referrals_for_analysis: int = int(os.getenv("FRAUD_MIN_REFERRALS", "15"))

    max_approvals_per_hour: int = int(os.getenv("FRAUD_MAX_APPROVALS_1H", "8"))
    missing_doc_ratio_threshold: float = float(os.getenv("FRAUD_MISSING_DOC_RATIO", "0.30"))
    min_reviews_for_velocity: int = int(os.getenv("FRAUD_MIN_REVIEWS", "5"))

    overlap_base_score: float = float(os.getenv("FRAUD_OVERLAP_BASE_SCORE", "65.0"))
    overlap_penalty_per_pair: float = float(os.getenv("FRAUD_OVERLAP_PENALTY", "10.0"))

    isolation_forest_contamination: float = float(os.getenv("FRAUD_IF_CONTAMINATION", "0.15"))


security_config = SecurityConfig()
fraud_config = FraudEngineConfig()