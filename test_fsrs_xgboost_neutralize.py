"""--xgboost_neutralize: named feature sets held at 0, recorded in result names and booster meta."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config import load_config
from models.fsrs_xgboost import (
    FEATURE_NAMES,
    XGBoostConfig,
    fit_fold_calibrator,
    NEUTRALIZE_SETS,
    check_global_meta,
    neutralized_features,
)


def test_sets_name_real_features():
    for names in NEUTRALIZE_SETS.values():
        assert set(names) <= set(FEATURE_NAMES)
    assert set(NEUTRALIZE_SETS["user_recall"]) < set(NEUTRALIZE_SETS["user_ewma"])


def test_result_name_and_validation():
    cfg = load_config(
        [
            "--algo",
            "FSRS-7",
            "--xgboost",
            "per-user",
            "--xgboost_neutralize",
            "user_recall",
        ]
    )
    assert cfg.get_evaluation_file_name() == "FSRS-7-xgboost-nz_user_recall"
    assert neutralized_features(cfg) == NEUTRALIZE_SETS["user_recall"]
    plain = load_config(["--algo", "FSRS-7", "--xgboost", "per-user"])
    assert neutralized_features(plain) == ()
    with pytest.raises(ValueError, match="requires --xgboost"):
        load_config(["--algo", "FSRS-7", "--xgboost_neutralize", "user_recall"])


def test_global_meta_must_match_neutralization():
    cfg = load_config(
        [
            "--algo",
            "FSRS-7",
            "--xgboost",
            "per-user",
            "--xgboost_neutralize",
            "user_ewma",
        ]
    )
    cfg.xgboost = "global"  # check_global_meta only reads these fields
    meta = {"scope": "global", "baseModel": "FSRS-7", "priorMode": "trained"}
    with pytest.raises(ValueError, match="neutralized features"):
        check_global_meta(meta, cfg)  # boosters trained without neutralization
    check_global_meta(
        {**meta, "neutralizedFeatures": list(NEUTRALIZE_SETS["user_ewma"])}, cfg
    )


def test_feature_order():
    assert FEATURE_NAMES == tuple(
        """
        fsrs_logit_p fsrs_p fsrs_s_long_log fsrs_s_short_log fsrs_s_ratio_log
        fsrs_d fsrs_r1 fsrs_r2 fsrs_r_gap fsrs_logit_vs_default log_delta_t
        is_same_day log_t_over_s_long log_t_over_s_short log_t_over_prev_t
        log_t_over_mean_t log_t_over_max_t subday_vs_day_gap log_rep_count
        log_non_sameday_reps log_lapses log_total_fails card_hist_recall_rate
        card_mean_rating last_raw_rating first_hist_rating consec_passes_log
        log_time_since_last_fail log_nth_today log_user_day_gap log_card_age
        user_ewma_recall_20 user_ewma_recall_200 user_mode_ewma_recall_50
        user_ewma_fsrs_err_50 user_mode_ewma_fsrs_err_100 prev_card_state
        log1p_prev_card_duration_ms
    """.split()
    )


def test_raw_card_history():
    cfg = load_config(["--algo", "FSRS-7", "--xgboost", "per-user"])
    raw = pd.DataFrame(
        {
            "card_id": [10, 20, 10, 10, 20, 10, 10],
            "rating": [3, 4, 0, 2, 3, 1, 4],
            "state": [1, 2, 3, 8, 0, 3, 0],
            "duration": [9, 0, 99, -1, 100, np.inf, 100],
            "elapsed_days": [1, 1, 0, 0, 2, 1, 1],
        }
    )
    from features.fsrs_engineer import FSRSFeatureEngineer

    engineer = FSRSFeatureEngineer(cfg)
    cfg.include_short_term = True
    columns = list(FEATURE_NAMES[-2:])
    expected = [
        [np.nan, np.nan],
        [np.nan, np.nan],
        [1, np.log(10)],
        [2, 0],
        [np.nan, np.nan],
        [3, np.nan],
    ]
    rows = engineer._common_preprocessing(raw.copy()).sort_values("review_th")
    np.testing.assert_allclose(rows[columns], expected)
    cfg.include_short_term = False
    rows = engineer._common_preprocessing(raw.copy()).set_index("review_th")
    assert 4 not in rows.index
    assert rows.loc[6, columns].isna().all()
    rows = engineer._common_preprocessing(raw.drop(columns=["state", "duration"]))
    assert rows[columns].isna().all().all()


def test_training_options():
    assert XGBoostConfig().max_depth == 6
    assert XGBoostConfig().alpha_max == 1.5
    assert load_config([]).xgboost_max_depth == 6
    cfg = load_config(["--xgboost_max_depth", "4", "--xgboost_alpha_max", "1.25"])
    assert (cfg.xgboost_max_depth, cfg.xgboost_alpha_max) == (4, 1.25)


@pytest.mark.parametrize(
    "delta, cap, expected", [(1, 1.5, np.log(3)), (1, 1.05, 1.05), (-1, 1.5, 0)]
)
def test_validation_alpha(monkeypatch, delta, cap, expected):
    # With three successes per failure, the optimal constant logit is log(3).
    n = 100
    y = np.tile([1, 1, 1, 0], n // 4)
    x = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    booster = SimpleNamespace(
        predict=lambda *a, **kw: np.full(n, delta), get_score=lambda **kw: {}
    )
    monkeypatch.setattr("models.fsrs_xgboost.xgb.train", lambda **kw: booster)
    arrays = (x, y, np.zeros(n), np.ones(n))
    fitted = fit_fold_calibrator(
        *arrays, *arrays, *arrays, config=XGBoostConfig(alpha_max=cap)
    )
    assert fitted.alpha == pytest.approx(expected, abs=1e-4)


def test_matrix_after_user_data_loading(tmp_path):
    from data_loader import UserDataLoader
    from models.fsrs_xgboost import (
        BaseStateArrays,
        build_feature_matrix,
        precompute_static_user_features,
    )

    cfg = load_config(
        ["--algo", "FSRS-7", "--xgboost", "per-user", "--short", "--secs"]
    )
    cfg.data_path = tmp_path
    partition = tmp_path / "revlogs" / "user_id=1"
    partition.mkdir(parents=True)
    n = 20
    pd.DataFrame(
        {
            "card_id": 1,
            "rating": 3,
            "elapsed_days": [0] + [1] * (n - 1),
            "elapsed_seconds": [0] + [86400] * (n - 1),
            "day_offset": range(n),
            "state": [9] + [2] * (n - 1),
            "duration": range(n),
        }
    ).to_parquet(partition / "part.parquet")
    rows = UserDataLoader(cfg).load_user_data(1)
    static = precompute_static_user_features(rows)
    ones = np.ones(len(rows))
    states = BaseStateArrays(*([ones] * 7))
    matrix, _ = build_feature_matrix(
        static,
        np.arange(len(rows)),
        states,
        ones,
        ones,
        ones,
        neutralize=NEUTRALIZE_SETS["user_recall"],
    )
    assert matrix.shape == (len(rows), 38)
    assert not matrix[:, FEATURE_NAMES.index("user_ewma_recall_20")].any()
    previous = rows.review_th.to_numpy() - 2
    np.testing.assert_allclose(matrix[:, 36], np.where(previous == 0, np.nan, 2))
    np.testing.assert_allclose(matrix[:, 37], np.log1p(previous))


def test_legacy_booster_predicts_from_first_36_columns():
    import xgboost as xgb
    from models.fsrs_xgboost import FittedBooster, predict_calibrated_prob

    x = np.arange(8 * 38, dtype=np.float32).reshape(8, 38)
    m = np.zeros(8, dtype=np.float32)
    legacy = xgb.DMatrix(
        x[:, :36],
        label=[0] * 4 + [1] * 4,
        base_margin=m,
        feature_names=list(FEATURE_NAMES[:36]),
        nthread=1,
    )
    booster = xgb.train(
        {"objective": "binary:logistic", "nthread": 1}, legacy, num_boost_round=1
    )
    fitted = FittedBooster(booster, 1, 1.0, 0.0, 0.0, 0.0, {})
    np.testing.assert_allclose(
        predict_calibrated_prob(fitted, x, m), booster.predict(legacy)
    )
