"""298-77 tooling: episode variety, blind selection, and the agreement check."""
import pytest
from envs import make_env
from eval.success_rule import (
    EpisodeSpec,
    agreement,
    candidate_specs,
    check,
    labelled_rows,
    rule_says,
    run_spec,
    select,
    write_check_report,
    zone,
)

PID = "fold_napkin_triangle"


@pytest.fixture(scope="module")
def env():
    e = make_env("grid")
    yield e
    e.close()


def test_clean_fold_passes_and_no_fold_fails(env):
    clean = run_spec(env, EpisodeSpec(PID, "L0", 0, "clean"))
    nothing = run_spec(env, EpisodeSpec(PID, "L0", 0, "partial", keep=0))
    assert clean["rule_success"] and zone(clean) == "clear_pass"
    assert not nothing["rule_success"] and zone(nothing) == "clear_fail"
    assert clean["images"]["final"].shape == (480, 640, 3)


def test_sloppier_place_points_score_worse(env):
    near, far = (run_spec(env, EpisodeSpec(PID, "L0", 0, "sloppy", offset=o)) for o in (0.01, 0.06))
    assert near["final_iou"] > far["final_iou"]


def test_candidates_cover_every_variant():
    variants = {s.variant for s in candidate_specs([PID])}
    assert variants == {"clean", "sloppy", "partial", "perturbed", "random"}


def _ep(i, iou, err, procedure=PID):
    return {"spec": {"procedure": procedure, "level": "L0", "variant": "clean", "offset": 0.0,
                     "keep": None, "perturbation": None},
            "final_iou": iou, "landmark_err_m": err, "id": f"E{i:02d}"}


def test_select_is_blind_and_balanced():
    pool = [_ep(i, 0.95, 0.005) for i in range(10)] + [_ep(i, 0.3, 0.2) for i in range(10)] + \
        [_ep(i, 0.75, 0.04) for i in range(20)]
    chosen = select(pool, n=12)
    assert [c["id"] for c in chosen] == [f"E{i:02d}" for i in range(1, 13)]
    zones = [zone(c) for c in chosen]
    assert zones.count("clear_pass") == 3 and zones.count("clear_fail") == 3
    assert zones != sorted(zones)        # shuffled, not grouped by zone


def test_agreement_and_report(tmp_path):
    manifest = [_ep(1, 0.95, 0.01), _ep(2, 0.5, 0.2), _ep(3, 0.8, 0.05), _ep(4, 0.9, None), _ep(5, 0.9, 0.01)]
    labels = {"E01": {"label": "success"}, "E02": {"label": "fail"}, "E03": {"label": "success"},
              "E04": {"label": "fail"}, "E05": {"label": "unsure"}}
    rows, skipped = labelled_rows(manifest, labels)
    assert len(rows) == 4 and skipped == ["E05 (unsure)"]
    a = agreement(rows, 0.75, 0.03)
    assert (a.tp, a.fp, a.fn, a.tn) == (1, 0, 1, 2)       # E03 is a miss; all-hidden E04 is a fail
    res = check(manifest, labels, 0.75, 0.03)
    assert not res["passes"] and [r["id"] for r in res["disagreements"]] == ["E03"]
    assert check(manifest, labels, 0.75, 0.06)["passes"]
    text = write_check_report(res, tmp_path).read_text()
    assert "3/4 = 75%" in text and (tmp_path / "success_rule_scatter_absolute.svg").exists()


def test_round2_selection_uses_variant_quotas_not_scores():
    from eval.success_rule import R2_QUOTA, select_by_variant
    pool = [dict(_ep(i, 0.5, 0.1, procedure=p), spec=dict(_ep(i, 0.5, 0.1, procedure=p)["spec"], variant=v))
            for i, (p, v) in enumerate((p, v) for p in ("a", "b", "c") for v in R2_QUOTA for _ in range(4))]
    chosen = select_by_variant(pool, quota={"clean": 2, "sloppy": 3})
    assert [c["spec"]["variant"] for c in chosen].count("sloppy") == 3
    assert len({c["spec"]["procedure"] for c in chosen if c["spec"]["variant"] == "sloppy"}) == 3
    assert all(c["id"].startswith("R") for c in chosen)


def test_aligned_rule_agreement():
    m = [dict(_ep(1, 0.5, None), aligned_iou=0.9, aligned_err_m=0.01),
         dict(_ep(2, 0.5, None), aligned_iou=0.4, aligned_err_m=0.2)]
    res = check(m, {"E01": {"label": "success"}, "E02": {"label": "fail"}}, 0.82, 0.05, rule="aligned")
    assert res["passes"] and res["rule"] == "aligned"


def test_rule_judges_shape_alone_when_the_target_hides_every_landmark():
    # As metrics.success: a two-hand quarter fold stacks all four corners.
    hidden = dict(_ep(1, 0.8, None), target_all_hidden=True)
    assert rule_says(hidden, 0.75, 0.03)
    assert not rule_says(dict(hidden, final_iou=0.6), 0.75, 0.03)
    assert not rule_says(dict(hidden, target_all_hidden=False), 0.75, 0.03)


def test_run_spec_records_whether_the_target_hides_every_landmark(env):
    ep = run_spec(env, EpisodeSpec(PID, "L0", 0, "clean"))
    assert ep["target_all_hidden"] is False
