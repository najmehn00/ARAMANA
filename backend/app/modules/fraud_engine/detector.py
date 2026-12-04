import uuid
from collections import Counter, defaultdict
from datetime import timedelta
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sqlalchemy.orm import Session

from app.core.config import fraud_config
from app.models.models import (
    AccessEvent,
    AnomalyAlert,
    ProfessionalProfile,
    ReferralRecord,
    SessionRecord,
    SupervisionReview,
)


def score_to_risk_level(score: float) -> str:
    if score >= 85:
        return "Critical"
    if score >= 65:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def _alert_exists(db: Session, category: str, primary_user_id: int) -> bool:
    existing = (
        db.query(AnomalyAlert)
        .filter(AnomalyAlert.anomaly_category == category)
        .all()
    )
    for a in existing:
        if primary_user_id in (a.related_user_ids or []):
            return True
    return False


# ==============================================================================
# SCENARIO 1: SWEEP-LINE INTERVAL OVERLAP DETECTION (NESTED & NON-ADJACENT)
# ==============================================================================

def find_overlapping_session_pairs(sessions: List[SessionRecord]) -> List[Dict]:
    """
    Sweep-line interval overlap detector.
    Identifies ALL overlapping pairs (including nested and non-adjacent intervals)
    for a single therapist's non-cancelled sessions.
    """
    if len(sessions) < 2:
        return []

    sorted_sessions = sorted(
        sessions,
        key=lambda s: (s.scheduled_start, s.scheduled_end, s.id or 0),
    )

    active_sessions: List[SessionRecord] = []
    overlaps: List[Dict] = []

    for current in sorted_sessions:
        active_sessions = [
            s for s in active_sessions if s.scheduled_end > current.scheduled_start
        ]

        for active in active_sessions:
            overlap_start = max(active.scheduled_start, current.scheduled_start)
            overlap_end = min(active.scheduled_end, current.scheduled_end)
            overlap_mins = int((overlap_end - overlap_start).total_seconds() // 60)

            if overlap_mins > 0:
                overlaps.append({
                    "session_a_id": active.id,
                    "session_b_id": current.id,
                    "session_a_window": f"{active.scheduled_start.isoformat()} -> {active.scheduled_end.isoformat()}",
                    "session_b_window": f"{current.scheduled_start.isoformat()} -> {current.scheduled_end.isoformat()}",
                    "overlap_minutes": overlap_mins,
                })

        active_sessions.append(current)

    return overlaps


def detect_overlapping_sessions(db: Session) -> List[AnomalyAlert]:
    alerts = []
    sessions = db.query(SessionRecord).filter(SessionRecord.status != "cancelled").all()
    by_therapist: Dict[int, List[SessionRecord]] = defaultdict(list)
    for s in sessions:
        by_therapist[s.therapist_id].append(s)

    for therapist_id, items in by_therapist.items():
        overlaps = find_overlapping_session_pairs(items)

        if overlaps and not _alert_exists(db, "therapist_overlapping_sessions", therapist_id):
            total_overlap_mins = sum(o["overlap_minutes"] for o in overlaps)
            risk_score = min(
                98.0,
                fraud_config.overlap_base_score + len(overlaps) * fraud_config.overlap_penalty_per_pair,
            )
            alert = AnomalyAlert(
                alert_uid=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                related_user_ids=[therapist_id],
                anomaly_category="therapist_overlapping_sessions",
                risk_score=risk_score,
                risk_level=score_to_risk_level(risk_score),
                detection_method="rule_based_sweep_line",
                supporting_evidence={
                    "overlap_count": len(overlaps),
                    "total_overlap_minutes": total_overlap_mins,
                    "overlapping_pairs": overlaps[:10],
                },
                explanation=(
                    f"Therapist #{therapist_id} has {len(overlaps)} overlapping session pair(s) "
                    f"totaling {total_overlap_mins} minutes, which is physically impossible for concurrent clinical delivery."
                ),
                recommended_action="Audit affected session logs with Clinical Supervisor and verify client attendance records.",
                investigation_status="open",
            )
            db.add(alert)
            alerts.append(alert)
    return alerts


# ==============================================================================
# SCENARIO 2: CONTEXT-AWARE ABNORMAL REFERRAL DETECTION
# ==============================================================================

def _build_therapist_context(db: Session) -> Dict[int, Dict]:
    profiles = db.query(ProfessionalProfile).all()
    sessions = db.query(SessionRecord).filter(SessionRecord.status != "cancelled").all()

    session_counts = Counter(s.therapist_id for s in sessions)
    spec_counts = Counter(
        p.specialization for p in profiles if p.employment_status == "active"
    )

    context: Dict[int, Dict] = {}
    for p in profiles:
        spec = p.specialization or "General"
        peers_in_spec = max(1, spec_counts.get(spec, 1))
        context[p.user_id] = {
            "specialization": spec,
            "employment_status": p.employment_status,
            "peers_in_same_specialty": peers_in_spec,
            "expected_specialty_share": 1.0 / peers_in_spec,
            "active_session_load": session_counts.get(p.user_id, 0),
        }
    return context


def evaluate_counselor_referral_behavior(
    counselor_id: int,
    counselor_referrals: List[ReferralRecord],
    all_non_policy_referrals: List[ReferralRecord],
    therapist_context: Dict[int, Dict],
    min_sample_size: int = 15,
) -> Optional[Dict]:
    non_policy = [r for r in counselor_referrals if not r.is_policy_assigned]
    total = len(non_policy)
    if total < min_sample_size:
        return None

    counts = Counter(r.therapist_id for r in non_policy)
    shares = {tid: c / total for tid, c in counts.items()}
    hhi = sum(s ** 2 for s in shares.values())
    top_tid, top_count = counts.most_common(1)[0]
    top_share = top_count / total

    t_info = therapist_context.get(
        top_tid,
        {
            "specialization": "General",
            "employment_status": "active",
            "peers_in_same_specialty": max(1, len(therapist_context)),
            "expected_specialty_share": 1.0 / max(1, len(therapist_context)),
            "active_session_load": 0,
        },
    )
    peers_in_spec = t_info["peers_in_same_specialty"]

    if peers_in_spec == 1:
        return None

    same_spec_tids = [
        tid for tid, info in therapist_context.items()
        if info["specialization"] == t_info["specialization"] and info["employment_status"] == "active"
    ]
    if same_spec_tids:
        total_spec_load = sum(therapist_context[tid]["active_session_load"] + 1 for tid in same_spec_tids)
        expected_share = (t_info["active_session_load"] + 1) / total_spec_load
    else:
        expected_share = t_info["expected_specialty_share"]

    excess_ratio = top_share / max(expected_share, 0.05)

    sorted_refs = sorted(non_policy, key=lambda r: r.created_at)
    latest_ts = sorted_refs[-1].created_at
    cutoff_ts = latest_ts - timedelta(days=30)

    recent_refs = [r for r in sorted_refs if r.created_at >= cutoff_ts]
    historical_refs = [r for r in sorted_refs if r.created_at < cutoff_ts]

    recent_top_share = (
        sum(1 for r in recent_refs if r.therapist_id == top_tid) / len(recent_refs)
        if recent_refs else top_share
    )
    historical_top_share = (
        sum(1 for r in historical_refs if r.therapist_id == top_tid) / len(historical_refs)
        if len(historical_refs) >= 5 else expected_share
    )
    temporal_shift = recent_top_share - historical_top_share

# 4. Peer Group Comparison (Compare against OTHER peer counselors so outlier doesn't skew baseline)
    by_peer: Dict[int, List[int]] = defaultdict(list)
    for r in all_non_policy_referrals:
        if not r.is_policy_assigned and r.assistant_counselor_id != counselor_id:
            by_peer[r.assistant_counselor_id].append(r.therapist_id)

    peer_max_shares = []
    for pid, tids in by_peer.items():
        if len(tids) >= max(5, min_sample_size // 2):
            p_top = Counter(tids).most_common(1)[0][1] / len(tids)
            peer_max_shares.append(p_top)

    if len(peer_max_shares) >= 1:
        peer_mean = float(np.mean(peer_max_shares))
        peer_std = float(np.std(peer_max_shares)) if len(peer_max_shares) >= 2 else 0.10
        peer_z_score = (top_share - peer_mean) / max(peer_std, 0.08)
    else:
        peer_z_score = (top_share - expected_share) / 0.15

    is_excessive_vs_specialty = excess_ratio >= 1.8 and top_share >= fraud_config.top_share_threshold
    is_anomalous_vs_peers_or_time = (peer_z_score >= 1.5) or (temporal_shift >= 0.25)

    if not (is_excessive_vs_specialty and is_anomalous_vs_peers_or_time and hhi >= fraud_config.hhi_threshold):
        return None

    raw_score = (
        45.0
        + min(20.0, (excess_ratio - 1.5) * 8.0)
        + min(15.0, max(0.0, peer_z_score) * 5.0)
        + min(15.0, max(0.0, temporal_shift) * 30.0)
    )
    risk_score = round(min(95.0, max(50.0, raw_score)), 1)

    return {
        "counselor_id": counselor_id,
        "top_therapist_id": top_tid,
        "risk_score": risk_score,
        "evidence": {
            "total_non_policy_referrals": total,
            "unique_therapists_referred": len(counts),
            "hhi_concentration_index": round(hhi, 3),
            "top_therapist_id": top_tid,
            "top_therapist_specialization": t_info["specialization"],
            "peers_in_same_specialty": peers_in_spec,
            "observed_top_share": round(top_share, 3),
            "expected_capacity_share": round(expected_share, 3),
            "excess_concentration_ratio": round(excess_ratio, 2),
            "historical_baseline_share": round(historical_top_share, 3),
            "recent_30d_share": round(recent_top_share, 3),
            "temporal_shift_delta": round(temporal_shift, 3),
            "peer_z_score": round(peer_z_score, 2),
        },
    }


def detect_abnormal_referrals(db: Session) -> List[AnomalyAlert]:
    alerts = []
    all_referrals = db.query(ReferralRecord).all()
    if not all_referrals:
        return alerts

    therapist_context = _build_therapist_context(db)

    G = nx.DiGraph()
    by_counselor: Dict[int, List[ReferralRecord]] = defaultdict(list)
    for r in all_referrals:
        by_counselor[r.assistant_counselor_id].append(r)
        if not r.is_policy_assigned:
            if G.has_edge(r.assistant_counselor_id, r.therapist_id):
                G[r.assistant_counselor_id][r.therapist_id]["weight"] += 1
            else:
                G.add_edge(r.assistant_counselor_id, r.therapist_id, weight=1)

    for counselor_id, refs in by_counselor.items():
        finding = evaluate_counselor_referral_behavior(
            counselor_id=counselor_id,
            counselor_referrals=refs,
            all_non_policy_referrals=all_referrals,
            therapist_context=therapist_context,
            min_sample_size=fraud_config.min_referrals_for_analysis,
        )
        if not finding:
            continue

        top_tid = finding["top_therapist_id"]
        ev = finding["evidence"]
        if G.has_edge(counselor_id, top_tid):
            ev["graph_edge_weight"] = G[counselor_id][top_tid]["weight"]

        if not _alert_exists(db, "abnormal_referral_network", counselor_id):
            alert = AnomalyAlert(
                alert_uid=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                related_user_ids=[counselor_id, top_tid],
                anomaly_category="abnormal_referral_network",
                risk_score=finding["risk_score"],
                risk_level=score_to_risk_level(finding["risk_score"]),
                detection_method="context_aware_statistical_and_graph",
                supporting_evidence=ev,
                explanation=(
                    f"Assistant Counselor #{counselor_id} routed {round(ev['observed_top_share'] * 100, 1)}% "
                    f"of non-policy referrals to Therapist #{top_tid} ({ev['top_therapist_specialization']}), "
                    f"which is {ev['excess_concentration_ratio']}x the expected specialty/capacity share "
                    f"(peer Z-score={ev['peer_z_score']}, temporal shift={round(ev['temporal_shift_delta']*100, 1)}%)."
                ),
                recommended_action="Audit referral justification notes, verify client intake criteria, and check for undisclosed conflicts of interest.",
                investigation_status="open",
            )
            db.add(alert)
            alerts.append(alert)
    return alerts


# ==============================================================================
# SCENARIO 3: SUPERVISOR APPROVAL VELOCITY & MISSING DOCUMENTATION
# ==============================================================================

def detect_unusual_supervisor_approvals(db: Session) -> List[AnomalyAlert]:
    alerts = []
    reviews = db.query(SupervisionReview).filter(SupervisionReview.decision == "approved").all()
    by_supervisor: Dict[int, List[SupervisionReview]] = defaultdict(list)
    for r in reviews:
        by_supervisor[r.supervisor_id].append(r)

    for sup_id, items in by_supervisor.items():
        if len(items) < fraud_config.min_reviews_for_velocity:
            continue
        items.sort(key=lambda x: x.reviewed_at)
        missing_docs = [r for r in items if not r.has_supporting_docs]
        max_in_hour = 0
        for i, r in enumerate(items):
            window_end = r.reviewed_at + timedelta(minutes=60)
            count = sum(1 for x in items[i:] if x.reviewed_at <= window_end)
            max_in_hour = max(max_in_hour, count)

        missing_ratio = len(missing_docs) / len(items)
        if max_in_hour >= fraud_config.max_approvals_per_hour or (
            len(missing_docs) >= 3 and missing_ratio >= fraud_config.missing_doc_ratio_threshold
        ):
            if not _alert_exists(db, "unusual_supervisor_approvals", sup_id):
                risk_score = round(min(96.0, 55.0 + max_in_hour * 2.0 + missing_ratio * 30.0), 1)
                alert = AnomalyAlert(
                    alert_uid=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                    related_user_ids=[sup_id],
                    anomaly_category="unusual_supervisor_approvals",
                    risk_score=risk_score,
                    risk_level=score_to_risk_level(risk_score),
                    detection_method="statistical_velocity_and_rule",
                    supporting_evidence={
                        "total_approvals": len(items),
                        "max_approvals_in_1h": max_in_hour,
                        "approvals_without_docs": len(missing_docs),
                        "missing_docs_ratio": round(missing_ratio, 3),
                        "sample_review_ids": [r.id for r in missing_docs[:5]],
                    },
                    explanation=(
                        f"Supervisor #{sup_id} approved up to {max_in_hour} reviews within 60 minutes, "
                        f"including {len(missing_docs)} record(s) lacking required supporting documentation."
                    ),
                    recommended_action="Re-audit flagged approvals and require missing clinical documentation before sign-off.",
                    investigation_status="open",
                )
                db.add(alert)
                alerts.append(alert)
    return alerts


# ==============================================================================
# SCENARIO 4: UNAUTHORIZED ACCESS / RBAC VIOLATIONS
# ==============================================================================

def detect_unauthorized_admin_activity(db: Session) -> List[AnomalyAlert]:
    alerts = []
    violations = db.query(AccessEvent).filter(AccessEvent.is_authorized == False).all()
    by_user: Dict[int, List[AccessEvent]] = defaultdict(list)
    for v in violations:
        by_user[v.user_id].append(v)

    for user_id, events in by_user.items():
        if not _alert_exists(db, "unauthorized_access_attempt", user_id):
            risk_score = round(min(99.0, 70.0 + len(events) * 6.0), 1)
            endpoints = list({e.endpoint for e in events})
            alert = AnomalyAlert(
                alert_uid=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                related_user_ids=[user_id],
                anomaly_category="unauthorized_access_attempt",
                risk_score=risk_score,
                risk_level=score_to_risk_level(risk_score),
                detection_method="rule_based_security_audit",
                supporting_evidence={
                    "violation_count": len(events),
                    "user_role": events[0].user_role,
                    "attempted_endpoints": endpoints,
                    "latest_attempt": max(e.timestamp for e in events).isoformat(),
                },
                explanation=(
                    f"Account #{user_id} (role: {events[0].user_role}) made {len(events)} unauthorized "
                    f"attempt(s) to access restricted resources ({', '.join(endpoints)})."
                ),
                recommended_action="Escalate to Platform Security & Compliance Reviewer; verify if account credentials are compromised.",
                investigation_status="open",
            )
            db.add(alert)
            alerts.append(alert)
    return alerts


# ==============================================================================
# SCENARIO 5: UNSUPERVISED ML BEHAVIORAL OUTLIERS
# ==============================================================================

def detect_ml_behavioral_outliers(db: Session) -> List[AnomalyAlert]:
    alerts = []
    sessions = db.query(SessionRecord).all()
    if len(sessions) < 10:
        return alerts

    rows = []
    by_therapist: Dict[int, List[SessionRecord]] = defaultdict(list)
    for s in sessions:
        by_therapist[s.therapist_id].append(s)

    for tid, items in by_therapist.items():
        total = len(items)
        cancelled = sum(1 for x in items if x.status == "cancelled")
        durations = [(x.scheduled_end - x.scheduled_start).total_seconds() / 60.0 for x in items]
        rows.append({
            "therapist_id": tid,
            "session_count": total,
            "cancel_rate": cancelled / total if total else 0.0,
            "avg_duration_mins": float(np.mean(durations)) if durations else 0.0,
        })

    df = pd.DataFrame(rows)
    if len(df) < 4:
        return alerts

    features = df[["session_count", "cancel_rate", "avg_duration_mins"]]
    model = IsolationForest(contamination=fraud_config.isolation_forest_contamination, random_state=42)
    df["pred"] = model.fit_predict(features)
    df["anomaly_score"] = model.decision_function(features)

    for _, row in df[df["pred"] == -1].iterrows():
        tid = int(row["therapist_id"])
        if not _alert_exists(db, "ml_behavioral_outlier", tid):
            risk_score = round(min(85.0, max(45.0, 60.0 - float(row["anomaly_score"]) * 100.0)), 1)
            alert = AnomalyAlert(
                alert_uid=f"ALT-{uuid.uuid4().hex[:8].upper()}",
                related_user_ids=[tid],
                anomaly_category="ml_behavioral_outlier",
                risk_score=risk_score,
                risk_level=score_to_risk_level(risk_score),
                detection_method="ml_isolation_forest",
                supporting_evidence={
                    "session_count": int(row["session_count"]),
                    "cancel_rate": round(float(row["cancel_rate"]), 3),
                    "avg_duration_mins": round(float(row["avg_duration_mins"]), 1),
                    "isolation_forest_score": round(float(row["anomaly_score"]), 4),
                },
                explanation=(
                    f"IsolationForest flagged Therapist #{tid} as a multi-feature behavioral outlier "
                    f"(sessions={int(row['session_count'])}, cancel_rate={round(float(row['cancel_rate'])*100, 1)}%, "
                    f"avg_duration={round(float(row['avg_duration_mins']), 1)}m)."
                ),
                recommended_action="Review longitudinal workload and cancellation patterns during next supervision cycle.",
                investigation_status="open",
            )
            db.add(alert)
            alerts.append(alert)
    return alerts


def run_full_detection_pipeline(db: Session) -> Dict:
    created = []
    created.extend(detect_overlapping_sessions(db))
    created.extend(detect_abnormal_referrals(db))
    created.extend(detect_unusual_supervisor_approvals(db))
    created.extend(detect_unauthorized_admin_activity(db))
    created.extend(detect_ml_behavioral_outliers(db))
    db.commit()
    return {
        "new_alerts_generated": len(created),
        "categories": dict(Counter(a.anomaly_category for a in created)),
    }