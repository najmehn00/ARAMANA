from datetime import datetime, timedelta
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.core.security import create_access_token, hash_password, verify_password
from app.main import app
from app.models.models import SessionRecord, SupervisionAssignment, User

engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_database():
    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)
    app.dependency_overrides.clear()

def test_unique_password_salts():
    h1 = hash_password("StrongPass123!")
    h2 = hash_password("StrongPass123!")
    assert h1 != h2  # Unique random salts prevent rainbow-table collisions
    assert verify_password("StrongPass123!", h1)
    assert verify_password("StrongPass123!", h2)
    assert not verify_password("WrongPass123!", h1)


def test_hr_cannot_escalate_to_platform_admin():
    db = TestingSessionLocal()
    hr_user = User(
        email="hr@aramana.ai",
        full_name="HR Admin",
        hashed_password=hash_password("HrPass123!"),
        role="hr_admin",
    )
    db.add(hr_user)
    db.commit()
    db.refresh(hr_user)

    token = create_access_token(hr_user.id, hr_user.role, hr_user.email)
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Attempt to create platform_admin -> MUST FAIL with 403
    resp_forbidden = client.post(
        "/api/hr/professionals",
        headers=headers,
        json={
            "email": "rogue_admin@aramana.ai",
            "full_name": "Rogue Admin",
            "password": "StrongPassword123!",
            "role": "platform_admin",
            "specialization": "Management",
            "license_number": "LIC-9999",
            "license_expiry": (datetime.utcnow() + timedelta(days=365)).isoformat(),
        },
    )
    assert resp_forbidden.status_code == 403

    # 2. Attempt to create therapist -> MUST SUCCEED with 201
    resp_allowed = client.post(
        "/api/hr/professionals",
        headers=headers,
        json={
            "email": "valid_therapist@aramana.ai",
            "full_name": "Valid Therapist",
            "password": "StrongPassword123!",
            "role": "therapist",
            "specialization": "CBT",
            "license_number": "LIC-1001",
            "license_expiry": (datetime.utcnow() + timedelta(days=365)).isoformat(),
        },
    )
    assert resp_allowed.status_code == 201
    db.close()


def test_supervisor_scope_enforcement_on_clinical_review():
    db = TestingSessionLocal()
    sup1 = User(email="sup1@aramana.ai", full_name="Sup 1", hashed_password=hash_password("Pass1234!"), role="clinical_supervisor")
    sup2 = User(email="sup2@aramana.ai", full_name="Sup 2", hashed_password=hash_password("Pass1234!"), role="clinical_supervisor")
    therapist_b = User(email="th_b@aramana.ai", full_name="Therapist B", hashed_password=hash_password("Pass1234!"), role="therapist")
    db.add_all([sup1, sup2, therapist_b])
    db.commit()

    # Assign therapist_b ONLY to sup2
    db.add(SupervisionAssignment(supervisor_id=sup2.id, supervisee_id=therapist_b.id, is_active=True))
    session_b = SessionRecord(
        therapist_id=therapist_b.id,
        client_pseudo_id="CL-001",
        scheduled_start=datetime.utcnow() - timedelta(hours=2),
        scheduled_end=datetime.utcnow() - timedelta(hours=1),
    )
    db.add(session_b)
    db.commit()

    # Sup1 tries to review Therapist B's session -> MUST FAIL with 403
    token_sup1 = create_access_token(sup1.id, sup1.role, sup1.email)
    resp_unauthorized = client.post(
        "/api/supervision/reviews",
        headers={"Authorization": f"Bearer {token_sup1}"},
        json={
            "session_id": session_b.id,
            "has_supporting_docs": True,
            "decision": "approved",
            "notes": "Unauthorized review attempt",
        },
    )
    assert resp_unauthorized.status_code == 403

    # Sup2 reviews Therapist B's session -> MUST SUCCEED with 201
    token_sup2 = create_access_token(sup2.id, sup2.role, sup2.email)
    resp_authorized = client.post(
        "/api/supervision/reviews",
        headers={"Authorization": f"Bearer {token_sup2}"},
        json={
            "session_id": session_b.id,
            "has_supporting_docs": True,
            "decision": "approved",
            "notes": "Session documentation verified.",
        },
    )
    assert resp_authorized.status_code == 201
    db.close()