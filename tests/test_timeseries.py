from timeseries import example


def test_run_example_returns_int():
    v = example.run_example()
    assert isinstance(v, int)
    assert v > 0
