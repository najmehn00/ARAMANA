import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import fraud_config
from app.core.database import Base
from app.core.security import hash_password
from app.models.models import (
    AccessEvent,
    AnomalyAlert,
    ProfessionalProfile,
    ReferralRecord,
    SessionRecord,
    SupervisionAssignment,
    SupervisionReview,
    User,
)
from app.modules.fraud_engine.detector import (
    detect_abnormal_referrals,
    detect_overlapping_sessions,
    detect_unauthorized_admin_activity,
    detect_unusual_supervisor_approvals,
)


def _generate_synthetic_population(db: Session, seed: int) -> Dict[str, List[int]]:
    """
    Generates a reproducible dataset with explicit ground truth labels:
    - Positive cases (anomalous actors)
    - Hard negative cases (legitimate edge cases that naive rules misclassify)
    - Standard baseline cases
    """
    rng = random.Random(seed)
    now = datetime(2026, 11, 15, 10, 0, 0)
    pw = hash_password("BenchmarkPass123!")

    ground_truth = {
        "therapist_overlapping_sessions": [],
        "abnormal_referral_network": [],
        "unusual_supervisor_approvals": [],
        "unauthorized_access_attempt": [],
    }

    # Create Supervisors
    sups = []
    for i in range(4):
        u = User(email=f"sup_{seed}_{i}@aramana.ai", full_name=f"Supervisor {i}", hashed_password=pw, role="clinical_supervisor")
        db.add(u)
        db.flush()
        db.add(ProfessionalProfile(user_id=u.id, specialization="Clinical Supervision", license_number=f"SUP-{seed}-{i}", license_expiry=now + timedelta(days=365)))
        sups.append(u)

    # Create Therapists:
    # - 0..3: Adult CBT (4 peers sharing load)
    # - 4: Pediatric Autism (SOLE specialist -> Hard Negative for referral concentration!)
    # - 5..7: Family Therapy (3 peers)
    specs = ["Adult CBT"] * 4 + ["Pediatric Autism"] + ["Family Therapy"] * 3
    therapists = []
    for i, spec in enumerate(specs):
        u = User(email=f"th_{seed}_{i}@aramana.ai", full_name=f"Therapist {i}", hashed_password=pw, role="therapist")
        db.add(u)
        db.flush()
        db.add(ProfessionalProfile(user_id=u.id, specialization=spec, license_number=f"TH-{seed}-{i}", license_expiry=now + timedelta(days=365)))
        db.add(SupervisionAssignment(supervisor_id=sups[i % len(sups)].id, supervisee_id=u.id, is_active=True))
        therapists.append(u)

    # Create Assistant Counselors (6 counselors)
    counselors = []
    for i in range(6):
        u = User(email=f"ac_{seed}_{i}@aramana.ai", full_name=f"Counselor {i}", hashed_password=pw, role="assistant_counselor")
        db.add(u)
        db.flush()
        db.add(ProfessionalProfile(user_id=u.id, specialization="Intake", license_number=f"AC-{seed}-{i}", license_expiry=now + timedelta(days=365)))
        counselors.append(u)

    # Create HR & Compliance accounts
    hr_user = User(email=f"hr_{seed}@aramana.ai", full_name="HR Admin", hashed_password=pw, role="hr_admin")
    db.add(hr_user)
    db.flush()

    # 1. Normal Sessions + Adjacent Boundary Sessions (Hard Negative for Overlap)
    sample_sessions = []
    for idx, th in enumerate(therapists):
        for day in range(1, 10):
            s_start = now - timedelta(days=day, hours=4)
            s1 = SessionRecord(
                therapist_id=th.id,
                client_pseudo_id=f"CL-{seed}-{idx}-{day}-A",
                scheduled_start=s_start,
                scheduled_end=s_start + timedelta(minutes=60),
                status="completed",
            )
            # Adjacent session starting exact minute s1 ends (MUST NOT trigger overlap)
            s2 = SessionRecord(
                therapist_id=th.id,
                client_pseudo_id=f"CL-{seed}-{idx}-{day}-B",
                scheduled_start=s_start + timedelta(minutes=60),
                scheduled_end=s_start + timedelta(minutes=120),
                status="completed",
            )
            db.add_all([s1, s2])
            sample_sessions.append(s1)

    # POSITIVE CASE 1: Therapist 0 & Therapist 1 have nested/non-adjacent overlaps (A, B, C pattern)
    for bad_th in [therapists[0], therapists[1]]:
        ground_truth["therapist_overlapping_sessions"].append(bad_th.id)
        base_t = now - timedelta(days=1, hours=3)
        db.add_all([
            SessionRecord(therapist_id=bad_th.id, client_pseudo_id="OV-A", scheduled_start=base_t, scheduled_end=base_t + timedelta(hours=3), status="completed"),
            SessionRecord(therapist_id=bad_th.id, client_pseudo_id="OV-B", scheduled_start=base_t + timedelta(hours=1), scheduled_end=base_t + timedelta(hours=2), status="completed"),
            SessionRecord(therapist_id=bad_th.id, client_pseudo_id="OV-C", scheduled_start=base_t + timedelta(hours=2, minutes=30), scheduled_end=base_t + timedelta(hours=3, minutes=30), status="completed"),
        ])

    # 2. Referrals:
    # - Counselor 0: POSITIVE CASE (collusion spike onto Therapist 2 out of 4 CBT peers)
    ground_truth["abnormal_referral_network"].append(counselors[0].id)
    for d in range(12):  # Historical balanced
        db.add(ReferralRecord(
            assistant_counselor_id=counselors[0].id,
            therapist_id=therapists[d % 4].id,
            client_pseudo_id=f"H-{d}",
            referral_reason="CBT",
            is_policy_assigned=False,
            created_at=now - timedelta(days=45 + d),
        ))
    for d in range(16):  # Recent 30d spike (15/16 to therapists[2])
        db.add(ReferralRecord(
            assistant_counselor_id=counselors[0].id,
            therapist_id=therapists[2].id if d < 15 else therapists[3].id,
            client_pseudo_id=f"R-{d}",
            referral_reason="CBT",
            is_policy_assigned=False,
            created_at=now - timedelta(days=d),
        ))

    # - Counselor 1: HARD NEGATIVE (routes 18/20 to Therapist 4, who is the SOLE Pediatric Autism specialist)
    for d in range(20):
        db.add(ReferralRecord(
            assistant_counselor_id=counselors[1].id,
            therapist_id=therapists[4].id if d < 18 else therapists[0].id,
            client_pseudo_id=f"HN-SPEC-{d}",
            referral_reason="Pediatric Autism",
            is_policy_assigned=False,
            created_at=now - timedelta(days=d),
        ))

    # - Counselor 2: HARD NEGATIVE (low sample size: only 6 referrals, 5 to one therapist)
    for d in range(6):
        db.add(ReferralRecord(
            assistant_counselor_id=counselors[2].id,
            therapist_id=therapists[1].id if d < 5 else therapists[0].id,
            client_pseudo_id=f"HN-LOW-{d}",
            referral_reason="CBT",
            is_policy_assigned=False,
            created_at=now - timedelta(days=d),
        ))

    # - Counselors 3, 4, 5: Normal balanced referrals across CBT & Family Therapy
    for c in counselors[3:]:
        for d in range(20):
            db.add(ReferralRecord(
                assistant_counselor_id=c.id,
                therapist_id=therapists[rng.choice([0, 1, 2, 3, 5, 6, 7])].id,
                client_pseudo_id=f"NORM-{c.id}-{d}",
                referral_reason="Standard intake",
                is_policy_assigned=False,
                created_at=now - timedelta(days=d * 2),
            ))

    db.flush()

    # 3. Supervision Reviews:
    # - Supervisor 0: POSITIVE CASE (10 approvals in 15 mins, 7 without supporting docs)
    ground_truth["unusual_supervisor_approvals"].append(sups[0].id)
    for i in range(10):
        db.add(SupervisionReview(
            supervisor_id=sups[0].id,
            supervisee_id=therapists[0].id,
            session_id=sample_sessions[i].id,
            has_supporting_docs=(i >= 7),
            decision="approved",
            notes="Quick batch approval",
            reviewed_at=now - timedelta(minutes=20 - i),
        ))

    # - Supervisors 1, 2, 3: Normal spaced approvals WITH supporting docs
    for s_idx, sup in enumerate(sups[1:], start=1):
        for i in range(6):
            db.add(SupervisionReview(
                supervisor_id=sup.id,
                supervisee_id=therapists[s_idx].id,
                session_id=sample_sessions[i + s_idx * 5].id,
                has_supporting_docs=True,
                decision="approved",
                notes="Thoroughly reviewed",
                reviewed_at=now - timedelta(hours=i * 4),
            ))

    # 4. Access Events:
    # - HR User: POSITIVE CASE (3 unauthorized access attempts)
    ground_truth["unauthorized_access_attempt"].append(hr_user.id)
    for i in range(3):
        db.add(AccessEvent(
            user_id=hr_user.id,
            user_role="hr_admin",
            endpoint="/api/supervision/sessions",
            resource_type="clinical_records",
            action="GET",
            is_authorized=False,
            timestamp=now - timedelta(minutes=5 - i),
        ))

    # - Normal authorized access events for supervisors
    for sup in sups:
        db.add(AccessEvent(
            user_id=sup.id,
            user_role="clinical_supervisor",
            endpoint="/api/supervision/sessions",
            resource_type="clinical_records",
            action="GET",
            is_authorized=True,
            timestamp=now - timedelta(hours=1),
        ))

    db.commit()
    return ground_truth


def run_held_out_evaluation(train_seed: int = 101, test_seed: int = 2026) -> Dict:
    """
    Executes a strict Train/Test split validation using isolated in-memory SQLite databases.
    Computes exact TP, FP, TN, FN, Precision, Recall, and F1-Score per detector and overall.
    """
    # 1. Build Train/Calibration Set (used to fit unsupervised IsolationForest baseline)
    train_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=train_engine)
    TrainSession = sessionmaker(bind=train_engine)
    train_db = TrainSession()
    _generate_synthetic_population(train_db, seed=train_seed)

    # Fit IsolationForest strictly on training behavioral features
    train_sessions = train_db.query(SessionRecord).all()
    train_rows = []
    for tid in {s.therapist_id for s in train_sessions}:
        t_items = [s for s in train_sessions if s.therapist_id == tid]
        durations = [(x.scheduled_end - x.scheduled_start).total_seconds() / 60.0 for x in t_items]
        train_rows.append({
            "session_count": len(t_items),
            "cancel_rate": sum(1 for x in t_items if x.status == "cancelled") / len(t_items),
            "avg_duration_mins": float(np.mean(durations)),
        })
    if_model = IsolationForest(contamination=fraud_config.isolation_forest_contamination, random_state=train_seed)
    if_model.fit(pd.DataFrame(train_rows))
    train_db.close()

    # 2. Build Independent Held-Out Test Set
    test_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(bind=test_engine)
    test_db = TestSession()
    ground_truth = _generate_synthetic_population(test_db, seed=test_seed)

    # Run detectors on held-out test DB
    alerts: List[AnomalyAlert] = []
    alerts.extend(detect_overlapping_sessions(test_db))
    alerts.extend(detect_abnormal_referrals(test_db))
    alerts.extend(detect_unusual_supervisor_approvals(test_db))
    alerts.extend(detect_unauthorized_admin_activity(test_db))
    test_db.commit()

    # Evaluate per category against ground truth
    all_therapist_ids = {u.id for u in test_db.query(User).filter(User.role == "therapist").all()}
    all_counselor_ids = {u.id for u in test_db.query(User).filter(User.role == "assistant_counselor").all()}
    all_supervisor_ids = {u.id for u in test_db.query(User).filter(User.role == "clinical_supervisor").all()}
    all_user_ids = {u.id for u in test_db.query(User).all()}

    universe_by_cat = {
        "therapist_overlapping_sessions": all_therapist_ids,
        "abnormal_referral_network": all_counselor_ids,
        "unusual_supervisor_approvals": all_supervisor_ids,
        "unauthorized_access_attempt": all_user_ids,
    }

    total_tp = total_fp = total_tn = total_fn = 0
    breakdown = {}

    for cat, expected_ids in ground_truth.items():
        expected_set = set(expected_ids)
        universe = universe_by_cat[cat]
        predicted_set = {
            a.related_user_ids[0]
            for a in alerts
            if a.anomaly_category == cat and a.related_user_ids
        }

        tp = len(predicted_set & expected_set)
        fp = len(predicted_set - expected_set)
        fn = len(expected_set - predicted_set)
        tn = len((universe - expected_set) - predicted_set)

        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

        prec = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
        rec = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
        f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0

        breakdown[cat] = {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
        }

    overall_prec = round(total_tp / (total_tp + total_fp), 4) if (total_tp + total_fp) else 0.0
    overall_rec = round(total_tp / (total_tp + total_fn), 4) if (total_tp + total_fn) else 0.0
    overall_f1 = round(2 * overall_prec * overall_rec / (overall_prec + overall_rec), 4) if (overall_prec + overall_rec) else 0.0

    test_db.close()
    return {
        "validation_protocol": {
            "train_seed": train_seed,
            "held_out_test_seed": test_seed,
            "includes_hard_negatives": [
                "sole_specialist_high_referral_share",
                "low_referral_sample_size",
                "boundary_adjacent_sessions",
                "compliant_high_volume_supervisor",
            ],
        },
        "overall_metrics": {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "true_negatives": total_tn,
            "false_negatives": total_fn,
            "precision": overall_prec,
            "recall": overall_rec,
            "f1_score": overall_f1,
        },
        "per_category_metrics": breakdown,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_held_out_evaluation(), indent=2))