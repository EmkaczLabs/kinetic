import pytest

from kinetic.filters import AdaptiveKalman, BoundedPredictor, ExponentialMovingAverage, make_filter
from kinetic.gestures import PRESETS, Config, apply_preset


def test_timestamp_aware_ema_smooths_a_step_and_resets():
    filter_ = ExponentialMovingAverage(cutoff=2.0)
    assert filter_(0.0, 0.0) == 0.0
    step = filter_(1.0, 1 / 30)
    assert 0.0 < step < 1.0
    filter_.reset()
    assert filter_(0.25, 2.0) == 0.25


def test_kalman_filter_tracks_updates_without_leaving_measurement_range():
    filter_ = AdaptiveKalman()
    assert filter_(0.0, 0.0) == 0.0
    value = filter_(1.0, 1 / 30)
    assert 0.0 < value < 1.0


def test_make_filter_selects_raw_and_rejects_unknown_algorithm():
    raw = make_filter("raw", 1.5, 5.0)
    assert raw(0.25, 0.0) == 0.25
    with pytest.raises(ValueError, match="Unknown smoothing"):
        make_filter("missing", 1.5, 5.0)


def test_prediction_is_disabled_by_default_and_displacement_is_bounded():
    predictor = BoundedPredictor(horizon_seconds=0.05, max_displacement=0.02)
    assert predictor(0.0, 0.0, 0.0) == (0.0, 0.0)
    x, y = predictor(1.0, 0.0, 1 / 30)
    assert x == pytest.approx(1.02)
    assert y == 0.0
    assert BoundedPredictor()(1.0, 0.0, 0.0) == (1.0, 0.0)


@pytest.mark.parametrize("name", PRESETS)
def test_cursor_presets_select_valid_filters(name):
    config = Config()
    apply_preset(config, name)
    assert config.smoothing in ("raw", "one-euro", "ema", "kalman")
