"""Public-only regression and output-exclusion checks (synthetic inputs)."""

import math
from pathlib import Path
import subprocess

import numpy as np

from aido_bba.audit_contract import (
    attribution_mass_coverage,
    fuzzy_state_label,
    measurement_triage_flags,
    rank_probability_separation,
)

ROOT = Path(__file__).resolve().parents[1]


def test_coverage_zero_mass_and_extreme_masks():
    assert math.isnan(attribution_mass_coverage([0, 0], [True, False]))
    assert attribution_mass_coverage([1, -3], [True, True]) == 1.0
    assert attribution_mass_coverage([1, -3], [False, False]) == 0.0
    assert math.isclose(
        attribution_mass_coverage([2, -6], [True, False]),
        attribution_mass_coverage([1, -3], [True, False]),
    )


def test_rank_separation_symmetry_and_identity():
    a = [0.2, 0.6, 1.0]
    b = [1.0, 0.6, 0.2]
    np.testing.assert_allclose(rank_probability_separation(a, b), [0.8, 0, 0.8])
    np.testing.assert_allclose(rank_probability_separation(a, b), rank_probability_separation(b, a))
    np.testing.assert_allclose(rank_probability_separation(a, a), [0, 0, 0])


def test_fuzzy_and_triage_boundary_behavior():
    assert fuzzy_state_label([0.1, 0.25]) == "shared_low"
    assert fuzzy_state_label([0.75, 0.75]) == "shared_high_1_2"
    flags = measurement_triage_flags(
        excess_coverage_mean=-0.005,
        excess_signed_residual_mean=0.005,
        repeat_state_consistency=0.60,
        repeat_instability_tier="not_high",
        label_model_discordance=False,
    )
    assert not any(flags.values())


def _ignored(path):
    result = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "--no-index", "-q", "--", path],
        capture_output=True,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr.decode(errors="replace")
    return result.returncode == 0


def test_common_private_paths_ignored_but_public_demo_inputs_remain_visible():
    for path in (
        "config.local.json",
        "data/placeholder.tsv",
        "AIDO-Data/placeholder.tsv",
        "outputs/run/patient_report.csv",
        "demo/demo_outputs/run_manifest.json",
        "Manuscripts/draft.docx",
        "Evidence/private.zip",
        ".env",
        "credentials.json",
    ):
        assert _ignored(path), path
    assert not _ignored("demo/demo_expression.csv")
    assert not _ignored("configs/config.example.json")
