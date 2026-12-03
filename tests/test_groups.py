"""Focused tests for source mapping and guarded proxy-group utilities."""

import pandas as pd
import pytest

from producevision360.groups import (
    authoritative_members,
    build_grouped_folds,
    capture_sequence_groups,
    class_group_support,
    group_fingerprint,
    grouping_publication_gate,
    inherit_augmentation_groups,
    map_manifest_to_source,
    mapping_fingerprint,
    mapping_summary,
    normalized_key_collisions,
    original_partition,
    provisional_proxy_groups,
    validate_group_assignments,
    validate_split_groups,
)


def manifest() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "sample_id": "a",
            "source_relative_path": "Training/Apple 1/0_100.jpg",
            "pipeline_partition": "Training",
            "class_label": "Apple 1",
            "filename": "0_100.jpg",
            "sha256": "ha",
        },
        {
            "sample_id": "b",
            "source_relative_path": "Validation/Apple 1/1_100.jpg",
            "pipeline_partition": "Validation",
            "class_label": "Apple 1",
            "filename": "1_100.jpg",
            "sha256": "hb",
        },
        {
            "sample_id": "c",
            "source_relative_path": "Test/Apple 1/0_100.jpg",
            "pipeline_partition": "Test",
            "class_label": "Apple 1",
            "filename": "0_100.jpg",
            "sha256": "hc",
        },
    ])


def members() -> list[str]:
    root = "fruits-360_100x100/fruits-360"
    return [
        f"{root}/Training/Apple 1/0_100.jpg",
        f"{root}/Training/Apple 1/1_100.jpg",
        f"{root}/Test/apple 1/0_100.jpg",
        "fruits-360-original-size/Apple 1/0.png",
        f"{root}/README.md",
    ]


def test_authoritative_root_filter_excludes_other_variants() -> None:
    result = authoritative_members(members())
    assert len(result) == 3
    assert result["raw_path"].str.startswith("fruits-360_100x100/fruits-360/").all()


def test_original_partition_restores_validation_to_training() -> None:
    assert original_partition("Training") == "Training"
    assert original_partition("Validation") == "Training"
    assert original_partition("Test") == "Test"
    with pytest.raises(ValueError, match="Unknown"):
        original_partition("Other")


def test_exact_mapping_is_partition_aware_and_case_insensitive() -> None:
    result = map_manifest_to_source(manifest(), members())
    assert result["mapping_status"].eq("mapped").all()
    assert result.set_index("sample_id").loc["b", "source_partition"] == "Training"
    assert "/Test/apple 1/" in result.set_index("sample_id").loc["c", "raw_path"]
    assert mapping_summary(result)["mapped_rate"] == 1.0


def test_mapping_preserves_ambiguous_and_unmatched_dispositions() -> None:
    duplicate = members() + ["fruits-360_100x100/fruits-360/Test/APPLE 1/0_100.jpg"]
    frame = manifest()
    frame.loc[1, "filename"] = "missing_100.jpg"
    result = map_manifest_to_source(frame, duplicate).set_index("sample_id")
    assert result.loc["b", "mapping_status"] == "unmatched"
    assert result.loc["c", "mapping_status"] == "ambiguous"
    assert result.loc["c", "candidate_count"] == 2


def test_normalized_collision_keeps_distinct_partitions_and_hashes() -> None:
    result = normalized_key_collisions(manifest())
    assert set(result["sample_id"]) == {"a", "c"}
    assert result["distinct_hashes"].eq(2).all()
    assert result["collision_disposition"].eq(
        "distinct_observations_across_partitions"
    ).all()


def test_provisional_groups_are_deterministic_and_transitive() -> None:
    source = map_manifest_to_source(manifest(), members())
    relationships = pd.DataFrame({
        "sample_id_a": ["a", "b"],
        "sample_id_b": ["b", "c"],
        "relationship_status": ["accepted", "accepted"],
    })
    first = provisional_proxy_groups(
        manifest(), source, relationships, rule_name="reviewed-sequence-v1"
    )
    second = provisional_proxy_groups(
        manifest(), source, relationships.iloc[::-1], rule_name="reviewed-sequence-v1"
    )
    assert first.set_index("sample_id")["provisional_group_id"].to_dict() == (
        second.set_index("sample_id")["provisional_group_id"].to_dict()
    )
    assert first["provisional_group_id"].nunique() == 1


def test_unresolved_mapping_blocks_group_construction() -> None:
    source = map_manifest_to_source(manifest(), members())
    source.loc[source["sample_id"] == "a", "mapping_status"] = "ambiguous"
    relationships = pd.DataFrame({
        "sample_id_a": ["a"],
        "sample_id_b": ["b"],
        "relationship_status": ["accepted"],
    })
    with pytest.raises(ValueError, match="Unresolved"):
        provisional_proxy_groups(manifest(), source, relationships, rule_name="rule")


def test_cross_label_relationship_is_rejected() -> None:
    frame = manifest()
    frame.loc[frame["sample_id"] == "c", "class_label"] = "Pear 1"
    source = map_manifest_to_source(frame.iloc[:2], members())
    source_c = map_manifest_to_source(
        frame.iloc[[2]],
        ["fruits-360_100x100/fruits-360/Test/Pear 1/0_100.jpg"],
    )
    source = pd.concat([source, source_c], ignore_index=True)
    relationships = pd.DataFrame({
        "sample_id_a": ["a"],
        "sample_id_b": ["c"],
        "relationship_status": ["accepted"],
    })
    with pytest.raises(ValueError, match="cross class"):
        provisional_proxy_groups(frame, source, relationships, rule_name="rule")


def test_class_support_requires_complete_assignments() -> None:
    groups = pd.DataFrame({
        "sample_id": ["a", "b", "c"],
        "provisional_group_id": ["g1", "g1", "g2"],
    })
    support = class_group_support(manifest(), groups)
    assert support.loc[0, "groups"] == 2
    assert support.loc[0, "images"] == 3
    with pytest.raises(ValueError, match="cover"):
        class_group_support(manifest(), groups.iloc[:2])


def test_augmentation_children_inherit_parent_group() -> None:
    lineage = pd.DataFrame({
        "child_path": ["aug/a.jpg"],
        "parent_sample_id": ["a"],
        "parent_found": [True],
        "conflicting_parent": [False],
    })
    groups = pd.DataFrame({"sample_id": ["a"], "provisional_group_id": ["g1"]})
    result = inherit_augmentation_groups(lineage, groups)
    assert result.loc[0, "provisional_group_id"] == "g1"


def test_split_validation_detects_group_overlap() -> None:
    valid = pd.DataFrame({
        "sample_id": ["a", "b", "c"],
        "group_id": ["g1", "g1", "g2"],
        "split": ["train", "train", "test"],
    })
    assert validate_split_groups(valid)["valid"]
    invalid = valid.copy()
    invalid.loc[1, "split"] = "test"
    assert validate_split_groups(invalid)["overlapping_groups"] == 1


def test_mapping_fingerprint_is_order_independent() -> None:
    source = map_manifest_to_source(manifest(), members())
    assert mapping_fingerprint(source) == mapping_fingerprint(source.iloc[::-1])


def test_capture_sequences_ignore_released_partition_and_are_deterministic() -> None:
    frame = manifest()
    frame["candidate_rotation_prefix"] = ["r0", "r0", "r0"]
    source = map_manifest_to_source(frame, members())
    first = capture_sequence_groups(frame, source)
    second = capture_sequence_groups(frame.iloc[::-1], source.iloc[::-1])
    assert first["group_id"].nunique() == 1
    assert group_fingerprint(first) == group_fingerprint(second)


def test_group_validation_enforces_known_pair_constraints() -> None:
    frame = manifest()
    frame["candidate_rotation_prefix"] = ["r0", "r0", "r1"]
    source = map_manifest_to_source(frame, members())
    groups = capture_sequence_groups(frame, source)
    constrained = pd.DataFrame({"sample_id_a": ["a"], "sample_id_b": ["b"]})
    assert validate_group_assignments(
        frame, groups, constrained_pairs=constrained
    )["valid"]
    constrained.loc[0, "sample_id_b"] = "c"
    assert validate_group_assignments(
        frame, groups, constrained_pairs=constrained
    )["constraint_violations"] == 1
    merged = capture_sequence_groups(
        frame, source, must_link_pairs=constrained
    )
    assert validate_group_assignments(
        frame, merged, constrained_pairs=constrained
    )["constraint_violations"] == 0


def test_publication_gate_uses_evidence_instead_of_fixed_blocker() -> None:
    frame = manifest()
    frame["candidate_rotation_prefix"] = ["r0", "r0", "r0"]
    source = map_manifest_to_source(frame, members())
    groups = capture_sequence_groups(frame, source)
    review = pd.DataFrame({"pair_id": ["p"], "annotation": ["same_sequence"]})
    rule = {
        "rule_id": "capture-axis-sequence-v1",
        "independent_unit": "capture_axis_sequence",
        "approval_status": "approved",
        "relationship_validation_complete": True,
        "limitations": ["Not a physical-object identity"],
    }
    decision = grouping_publication_gate(
        frame, source, review, rule, groups=groups, minimum_groups_per_class=2
    )
    assert decision["groups_ready_for_publication"]
    assert not decision["splits_ready_for_publication"]
    assert decision["classes_below_minimum_group_support"] == 1


def test_grouped_folds_reject_insufficient_class_support() -> None:
    frame = manifest()
    frame["candidate_rotation_prefix"] = ["r0", "r0", "r1"]
    source = map_manifest_to_source(frame, members())
    groups = capture_sequence_groups(frame, source)
    with pytest.raises(ValueError, match="fewer than 3"):
        build_grouped_folds(frame, groups, n_splits=3)
