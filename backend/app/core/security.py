import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Set

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import security_config
from app.core.database import get_db
from app.models.models import AccessEvent, AuditLog, SupervisionAssignment, User

bearer_scheme = HTTPBearer(auto_error=False)

# Valid system roles
ALL_ROLES: Set[str] = {
    "platform_admin",
    "hr_admin",
    "clinical_supervisor",
    "therapist",
    "assistant_counselor",
    "compliance_reviewer",
}

# Strict RBAC Hierarchy: defines which roles each creator role is permitted to provision
ROLE_CREATION_MATRIX: Dict[str, Set[str]] = {
    "platform_admin": {
        "platform_admin",
        "hr_admin",
        "clinical_supervisor",
        "therapist",
        "assistant_counselor",
        "compliance_reviewer",
    },
    "hr_admin": {
        "clinical_supervisor",
        "therapist",
        "assistant_counselor",
    },
}


def hash_password(password: str) -> str:
    """Hashes a password using PBKDF2-HMAC-SHA256 with a unique 16-byte cryptographic salt."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return f"{salt}${dk.hex()}"


def verify_password(plain_password: str, stored_password: str) -> bool:
    """Verifies a plain password against a stored 'salt$hash' string in constant time."""
    try:
        salt, expected_hash = stored_password.split("$", 1)
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return hmac.compare_digest(dk.hex(), expected_hash)


def create_access_token(user_id: int, role: str, email: str) -> str:
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=security_config.access_token_expire_minutes)
    payload = {
        "sub": str(user_id),
        "role": role,
        "email": email,
        "iat": now,
        "exp": expire,
        "jti": secrets.token_hex(8),
    }
    return jwt.encode(payload, security_config.secret_key, algorithm=security_config.algorithm)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = jwt.decode(
            credentials.credentials,
            security_config.secret_key,
            algorithms=[security_config.algorithm],
            options={"require": ["sub", "exp", "role"]},
        )
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, ValueError, KeyError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.query(User).filter(User.id == user_id, User.is_active == True).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or deactivated",
        )
    return user


def log_audit(db: Session, actor_id: int, action: str, target_table: str, target_id: str, details: dict):
    entry = AuditLog(
        actor_id=actor_id,
        action=action,
        target_table=target_table,
        target_id=str(target_id),
        details=details,
    )
    db.add(entry)
    db.commit()


def record_access_event(
    db: Session,
    user: User,
    request: Request,
    resource_type: str,
    is_authorized: bool,
):
    event = AccessEvent(
        user_id=user.id,
        user_role=user.role,
        endpoint=str(request.url.path),
        resource_type=resource_type,
        action=request.method,
        is_authorized=is_authorized,
        ip_address=request.client.host if request.client else "127.0.0.1",
    )
    db.add(event)
    db.commit()


def require_roles(allowed_roles: List[str], resource_type: str):
    """
    RBAC dependency that enforces role-based access AND logs every access attempt
    (authorized or unauthorized) into access_events.
    """
    def role_checker(
        request: Request,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> User:
        is_allowed = current_user.role in allowed_roles
        record_access_event(db, current_user, request, resource_type, is_allowed)

        if not is_allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user.role}' is not authorized to access '{resource_type}'.",
            )
        return current_user

    return role_checker


def validate_role_creation_permission(creator: User, target_role: str) -> None:
    """Prevents privilege escalation (e.g., HR Admin attempting to create a Platform Admin)."""
    if target_role not in ALL_ROLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid target role: '{target_role}'.",
        )
    allowed_targets = ROLE_CREATION_MATRIX.get(creator.role, set())
    if target_role not in allowed_targets:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{creator.role}' is not permitted to create users with role '{target_role}'.",
        )


def verify_supervision_scope(db: Session, supervisor_id: int, supervisee_id: int) -> bool:
    """Checks whether an active supervision relationship exists between supervisor and supervisee."""
    assignment = (
        db.query(SupervisionAssignment)
        .filter(
            SupervisionAssignment.supervisor_id == supervisor_id,
            SupervisionAssignment.supervisee_id == supervisee_id,
            SupervisionAssignment.is_active == True,
        )
        .first()
    )
    return assignment is not None