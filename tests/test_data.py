from stationwatch.data import fingerprint, make_split


def test_split_sizes_and_no_overlap(df, splits):
    assert (len(splits.train), len(splits.val), len(splits.test)) == (3600, 1200, 1200)
    parts = [set(splits.train.index), set(splits.val.index), set(splits.test.index)]
    assert not parts[0] & parts[1]
    assert not parts[0] & parts[2]
    assert not parts[1] & parts[2]
    assert set().union(*parts) == set(df.index)


def test_split_keeps_label_share(df, splits):
    overall = df["runs_empty"].mean()
    for part in (splits.train, splits.val, splits.test):
        assert abs(part["runs_empty"].mean() - overall) < 0.005


def test_same_seed_same_fingerprint_different_seed_different(df, splits):
    again = make_split(df, 42)
    other = make_split(df, 43)
    assert fingerprint(again.train) == fingerprint(splits.train)
    assert fingerprint(other.train) != fingerprint(splits.train)
