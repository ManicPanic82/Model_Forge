from model_forge.app.loss_chart import LossChart


def test_validation_series_is_kept_as_sparse_measurements(qtbot):
    chart = LossChart()
    qtbot.addWidget(chart)

    chart.set_series(
        training=[2.0, 1.8, 1.6, 1.4],
        validation=[1.9, 1.5],
        training_steps=[1, 2, 3, 4],
        validation_steps=[2, 4],
    )

    assert chart.training_steps == [1, 2, 3, 4]
    assert chart.validation_steps == [2, 4]
    assert chart.validation == [1.9, 1.5]


def test_loss_chart_filters_non_finite_points(qtbot):
    chart = LossChart()
    qtbot.addWidget(chart)

    chart.set_series(
        training=[2.0, float("nan"), 1.5, float("inf")],
        validation=[1.8, float("nan")],
        training_steps=[1, 2, 3, 4],
        validation_steps=[2, 4],
    )

    assert chart.training_steps == [1, 3]
    assert chart.training == [2.0, 1.5]
    assert chart.validation_steps == [2]
