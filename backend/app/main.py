import logging
import time
import uuid
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, EmailStr
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import security_config
from app.core.database import Base, engine, get_db
from app.core.security import create_access_token, verify_password
from app.models.models import User
from app.modules.fraud_engine.benchmark import run_held_out_evaluation
from app.modules.fraud_engine.router import router as fraud_router
from app.modules.hr.router import router as hr_router
from app.modules.integration.router import router as integration_router
from app.modules.supervision.router import router as supervision_router

# Structured application logger
logging.basicConfig(
    level=logging.INFO,
    format='{"timestamp":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}',
)
logger = logging.getLogger("aramana.governance")

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="ARAMANA Intelligent Workforce Governance & Anomaly Detection Service",
    description=(
        "Production-hardened microservice for RBAC Workforce Governance, Clinical Supervision Scope Enforcement, "
        "and Explainable Hybrid Anomaly Detection."
    ),
    version="2.0.0",
)


@app.middleware("http")
async def request_tracing_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        f"request_id={request_id} method={request.method} path={request.url.path} "
        f"status={response.status_code} duration_ms={duration_ms}"
    )
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred. Please contact platform support."},
    )


app.include_router(hr_router)
app.include_router(supervision_router)
app.include_router(fraud_router)
app.include_router(integration_router)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


@app.get("/health", tags=["Operations"])
def health_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_status = "healthy"
    except Exception as e:
        logger.error(f"Database healthcheck failed: {e}")
        raise HTTPException(status_code=503, detail="Database unavailable")
    return {
        "status": "ok",
        "service": "aramana-governance-ai",
        "version": "2.0.0",
        "environment": security_config.environment,
        "database": db_status,
    }


@app.post("/api/auth/login", tags=["Authentication"])
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        logger.warning(f"Failed login attempt for email={payload.email}")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is suspended or terminated")
    token = create_access_token(user.id, user.role, user.email)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user.id, "full_name": user.full_name, "email": user.email, "role": user.role},
    }


@app.get("/api/fraud/benchmark", tags=["Module C: AI Fraud & Anomaly Detection"])
def get_held_out_validation_report():
    """Runs isolated Train/Held-Out Test benchmark with hard negatives and confusion matrix metrics."""
    return run_held_out_evaluation()


if security_config.environment != "production":
    @app.get("/api/auth/demo-accounts", tags=["Authentication"])
    def list_demo_accounts(db: Session = Depends(get_db)):
        users = db.query(User).all()
        return {
            "accounts": [
                {"id": u.id, "email": u.email, "full_name": u.full_name, "role": u.role}
                for u in users
            ]
        }


@app.get("/", include_in_schema=False)
def serve_frontend():
    frontend_path = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
    if frontend_path.exists():
        return FileResponse(frontend_path)
    return {"message": "ARAMANA Governance API v2.0 is running. Visit /docs for Swagger UI."}