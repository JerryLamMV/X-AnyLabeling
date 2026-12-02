"""Unit tests for unified aircraft proposals and deterministic one-to-one matching."""

from __future__ import annotations

import pytest

from anylabeling.services.auto_labeling.aircraft.proposals import (
    MatchingConfig,
    Proposal,
    ProposalCluster,
    match_sources,
    size_bucket,
)


def _cfg() -> MatchingConfig:
    return MatchingConfig(
        iou_thresholds={"<15": 0.35, "15-30": 0.45, "30-60": 0.50, ">60": 0.55},
        centre_pads={"<15": 4.0, "15-30": 6.0, "30-60": 8.0, ">60": 12.0},
    )


def test_tiny_border_proposal_requires_valid_geometry():
    assert size_bucket((0.0, 0.0, 10.0, 8.0)) == "<15"
    assert size_bucket((0.0, 0.0, 20.0, 15.0)) == "15-30"
    assert size_bucket((0.0, 0.0, 40.0, 30.0)) == "30-60"
    assert size_bucket((0.0, 0.0, 80.0, 60.0)) == ">60"
    with pytest.raises(ValueError):
        Proposal.from_xyxy(
            "p", "r7", "FixedWing", 0.9, (float("nan"), 0, 10, 10), "hash", 1280
        )
    with pytest.raises(ValueError):
        Proposal.from_xyxy(
            "p", "r7", "FixedWing", 0.9, (20, 10, 10, 30), "hash", 1280
        )
    with pytest.raises(ValueError):
        Proposal.from_xyxy(
            "p",
            "r7",
            "FixedWing",
            0.9,
            (1920, 10, 1930, 20),
            "hash",
            1280,
            image_size=(1920, 1080),
        )
    with pytest.raises(ValueError):
        Proposal.from_xyxy(
            "p", "r7", "UnknownClass", 0.9, (0, 0, 10, 10), "hash", 1280
        )


def test_class_conflict_and_localization_conflict_and_single_source():
    p_r7_agree = Proposal.from_xyxy(
        "r7_1", "r7", "FixedWing", 0.91, (100, 100, 160, 140), "h7", 1280
    )
    p_r4_agree = Proposal.from_xyxy(
        "r4_1", "r4", "FixedWing", 0.85, (102, 101, 159, 139), "h4", 1920
    )

    p_r7_cls = Proposal.from_xyxy(
        "r7_2", "r7", "FixedWing", 0.88, (300, 300, 360, 340), "h7", 1280
    )
    p_r4_cls = Proposal.from_xyxy(
        "r4_2", "r4", "MultRotor", 0.80, (301, 300, 359, 341), "h4", 1920
    )

    # Moderate overlap below tight IoU threshold -> localization_conflict
    p_r7_loc = Proposal.from_xyxy(
        "r7_3", "r7", "MultRotor", 0.77, (500, 500, 560, 560), "h7", 1280
    )
    p_r4_loc = Proposal.from_xyxy(
        "r4_3", "r4", "MultRotor", 0.72, (526, 520, 586, 580), "h4", 1920
    )

    p_rf_only = Proposal.from_xyxy(
        "rf_1", "rfdetr", "MultRotor", 0.65, (800, 200, 840, 240), "hrf", 704
    )

    clusters = match_sources(
        [p_r7_agree, p_r4_agree, p_r7_cls, p_r4_cls, p_r7_loc, p_r4_loc, p_rf_only],
        _cfg(),
    )
    by_anchor = {c.anchor.proposal_id: c for c in clusters}

    assert by_anchor["r7_1"].relation == "agree"
    assert by_anchor["r7_2"].relation == "class_conflict"
    assert by_anchor["r7_3"].relation == "localization_conflict"
    assert by_anchor["rf_1"].relation == "rfdetr_only"


def test_same_source_duplicates_never_form_multi_model_consensus():
    p1 = Proposal.from_xyxy("r7_a", "r7", "FixedWing", 0.9, (10, 10, 50, 50), "h7", 1280)
    p2 = Proposal.from_xyxy("r7_b", "r7", "FixedWing", 0.8, (11, 11, 51, 51), "h7", 1280)

    clusters = match_sources([p1, p2], _cfg())

    assert len(clusters) == 2
    assert all(len(c.proposals) == 1 for c in clusters)
    assert all(c.relation == "r7_only" for c in clusters)


def test_dense_targets_are_matched_one_to_one():
    r7_a = Proposal.from_xyxy("r7_a", "r7", "MultRotor", 0.9, (100, 100, 130, 130), "h7", 1280)
    r7_b = Proposal.from_xyxy("r7_b", "r7", "MultRotor", 0.85, (118, 100, 148, 130), "h7", 1280)
    r4_a = Proposal.from_xyxy("r4_a", "r4", "MultRotor", 0.88, (101, 100, 131, 130), "h4", 1920)
    r4_b = Proposal.from_xyxy("r4_b", "r4", "MultRotor", 0.82, (119, 100, 149, 130), "h4", 1920)

    clusters = match_sources([r7_a, r7_b, r4_a, r4_b], _cfg())

    assert len(clusters) == 2
    assigned_pairs = {
        tuple(p.proposal_id for p in c.proposals) for c in clusters
    }
    assert assigned_pairs == {("r7_a", "r4_a"), ("r7_b", "r4_b")}
    for c in clusters:
        sources = [p.source for p in c.proposals]
        assert len(sources) == len(set(sources))


def test_three_source_matching_is_deterministic_under_input_shuffling():
    r7 = Proposal.from_xyxy("r7_1", "r7", "FixedWing", 0.9, (200, 200, 240, 230), "h7", 1280)
    r4 = Proposal.from_xyxy("r4_1", "r4", "FixedWing", 0.85, (202, 200, 242, 230), "h4", 1920)
    rf = Proposal.from_xyxy("rf_1", "rfdetr", "FixedWing", 0.78, (201, 201, 241, 231), "hrf", 704)

    forward = match_sources([r7, r4, rf], _cfg())
    reversed_in = match_sources([rf, r4, r7], _cfg())

    assert len(forward) == len(reversed_in) == 1
    assert [p.proposal_id for p in forward[0].proposals] == ["r7_1", "r4_1", "rf_1"]
    assert [p.proposal_id for p in reversed_in[0].proposals] == ["r7_1", "r4_1", "rf_1"]
    assert forward[0].anchor.proposal_id == "r7_1"
    assert forward[0].relation == "agree"
