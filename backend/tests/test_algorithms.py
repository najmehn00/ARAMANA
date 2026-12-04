from datetime import datetime, timedelta
from app.models.models import ReferralRecord, SessionRecord
from app.modules.fraud_engine.detector import (
    evaluate_counselor_referral_behavior,
    find_overlapping_session_pairs,
)


def test_overlapping_sessions_nested_and_non_adjacent():
    """
    Exact benchmark test requested in technical review:
      - Session A: 09:00 -> 12:00
      - Session B: 10:00 -> 11:00
      - Session C: 11:30 -> 12:30
    Expected: BOTH (A, B) and (A, C) overlaps are detected.
    """
    base = datetime(2026, 11, 10, 0, 0)
    session_a = SessionRecord(
        id=1,
        therapist_id=10,
        client_pseudo_id="C1",
        scheduled_start=base.replace(hour=9, minute=0),
        scheduled_end=base.replace(hour=12, minute=0),
    )
    session_b = SessionRecord(
        id=2,
        therapist_id=10,
        client_pseudo_id="C2",
        scheduled_start=base.replace(hour=10, minute=0),
        scheduled_end=base.replace(hour=11, minute=0),
    )
    session_c = SessionRecord(
        id=3,
        therapist_id=10,
        client_pseudo_id="C3",
        scheduled_start=base.replace(hour=11, minute=30),
        scheduled_end=base.replace(hour=12, minute=30),
    )

    overlaps = find_overlapping_session_pairs([session_a, session_b, session_c])
    pairs = {(o["session_a_id"], o["session_b_id"]): o["overlap_minutes"] for o in overlaps}

    assert len(pairs) == 2
    assert pairs[(1, 2)] == 60  # A overlaps B by 60 mins
    assert pairs[(1, 3)] == 30  # A overlaps C by 30 mins


def test_boundary_adjacent_sessions_not_flagged():
    """Sessions touching at exact boundary (10:00-11:00 and 11:00-12:00) must NOT overlap."""
    base = datetime(2026, 11, 10, 0, 0)
    s1 = SessionRecord(id=1, therapist_id=10, client_pseudo_id="C1", scheduled_start=base.replace(hour=10), scheduled_end=base.replace(hour=11))
    s2 = SessionRecord(id=2, therapist_id=10, client_pseudo_id="C2", scheduled_start=base.replace(hour=11), scheduled_end=base.replace(hour=12))
    assert find_overlapping_session_pairs([s1, s2]) == []


def test_referral_sole_specialist_not_flagged_as_false_positive():
    """High concentration to the ONLY specialist in a field is clinically legitimate."""
    now = datetime(2026, 11, 15, 12, 0)
    # Therapist 101 is the sole Pediatric Autism specialist
    therapist_context = {
        101: {"specialization": "Pediatric Autism", "employment_status": "active", "peers_in_same_specialty": 1, "expected_specialty_share": 1.0, "active_session_load": 20},
        102: {"specialization": "Adult CBT", "employment_status": "active", "peers_in_same_specialty": 2, "expected_specialty_share": 0.5, "active_session_load": 20},
        103: {"specialization": "Adult CBT", "employment_status": "active", "peers_in_same_specialty": 2, "expected_specialty_share": 0.5, "active_session_load": 20},
    }
    refs = [
        ReferralRecord(assistant_counselor_id=1, therapist_id=101, client_pseudo_id=f"CL-{i}", referral_reason="Autism", is_policy_assigned=False, created_at=now - timedelta(days=i))
        for i in range(18)
    ] + [
        ReferralRecord(assistant_counselor_id=1, therapist_id=102, client_pseudo_id="CL-99", referral_reason="CBT", is_policy_assigned=False, created_at=now)
    ]

    result = evaluate_counselor_referral_behavior(1, refs, refs, therapist_context, min_sample_size=15)
    assert result is None


def test_referral_collusion_with_temporal_spike_detected():
    """Sudden concentration onto 1 of 4 equal-capacity CBT therapists MUST be flagged."""
    now = datetime(2026, 11, 15, 12, 0)
    therapist_context = {
        tid: {"specialization": "Adult CBT", "employment_status": "active", "peers_in_same_specialty": 4, "expected_specialty_share": 0.25, "active_session_load": 15}
        for tid in (101, 102, 103, 104)
    }

    # Historical: balanced referrals across 101..104
    historical = [
        ReferralRecord(assistant_counselor_id=1, therapist_id=101 + (i % 4), client_pseudo_id=f"H-{i}", referral_reason="CBT", is_policy_assigned=False, created_at=now - timedelta(days=45 + i))
        for i in range(12)
    ]
    # Recent 30 days: 14 out of 15 routed exclusively to therapist 101
    recent = [
        ReferralRecord(assistant_counselor_id=1, therapist_id=101 if i < 14 else 102, client_pseudo_id=f"R-{i}", referral_reason="CBT", is_policy_assigned=False, created_at=now - timedelta(days=i))
        for i in range(15)
    ]
    # Peer counselor 2 distributes evenly
    peer_refs = [
        ReferralRecord(assistant_counselor_id=2, therapist_id=101 + (i % 4), client_pseudo_id=f"P-{i}", referral_reason="CBT", is_policy_assigned=False, created_at=now - timedelta(days=i))
        for i in range(20)
    ]

    all_refs = historical + recent + peer_refs
    result = evaluate_counselor_referral_behavior(1, historical + recent, all_refs, therapist_context, min_sample_size=15)
    assert result is not None
    assert result["top_therapist_id"] == 101
    assert result["evidence"]["excess_concentration_ratio"] > 2.0