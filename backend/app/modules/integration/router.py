import hmac
import os
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.models import SessionRecord
from app.modules.fraud_engine.detector import find_overlapping_session_pairs

router = APIRouter(prefix="/api/v1/integration", tags=["Core Go Platform Integration"])

INTERNAL_SERVICE_TOKEN = os.getenv("INTERNAL_SERVICE_TOKEN", "aramana-go-bridge-dev-token")


def verify_internal_service_token(x_service_token: Optional[str] = Header(default=None)):
    """Authenticates service-to-service calls originating from the ARAMANA Go Core."""
    if not x_service_token or not hmac.compare_digest(x_service_token, INTERNAL_SERVICE_TOKEN):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Service-Token for internal service integration.",
        )


class SessionValidationRequest(BaseModel):
    therapist_id: int
    candidate_session_id: Optional[int] = None
    scheduled_start: datetime
    scheduled_end: datetime


class SessionValidationResponse(BaseModel):
    has_conflict: bool
    conflict_count: int
    conflicts: List[dict]


@router.post(
    "/validate-session",
    response_model=SessionValidationResponse,
    dependencies=[Depends(verify_internal_service_token)],
)
def validate_session_schedule(
    payload: SessionValidationRequest,
    db: Session = Depends(get_db),
):
    """
    Synchronous pre-booking hook for the ARAMANA Go Core.
    Checks whether a proposed session interval overlaps with any existing non-cancelled
    session for the given therapist using the Sweep-Line detector.
    """
    if payload.scheduled_end <= payload.scheduled_start:
        raise HTTPException(status_code=400, detail="scheduled_end must be after scheduled_start")

    existing_sessions = (
        db.query(SessionRecord)
        .filter(
            SessionRecord.therapist_id == payload.therapist_id,
            SessionRecord.status != "cancelled",
        )
        .all()
    )

    candidate = SessionRecord(
        id=payload.candidate_session_id or -1,
        therapist_id=payload.therapist_id,
        client_pseudo_id="CANDIDATE",
        scheduled_start=payload.scheduled_start,
        scheduled_end=payload.scheduled_end,
    )

    all_overlaps = find_overlapping_session_pairs(existing_sessions + [candidate])
    candidate_conflicts = [
        o for o in all_overlaps
        if o["session_a_id"] == candidate.id or o["session_b_id"] == candidate.id
    ]

    return SessionValidationResponse(
        has_conflict=len(candidate_conflicts) > 0,
        conflict_count=len(candidate_conflicts),
        conflicts=candidate_conflicts,
    )