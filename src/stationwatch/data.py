"""Load the invented station-hours, split them once, fingerprint the training rows."""

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_data() -> pd.DataFrame:
    """The 6,000 invented rows, made with the default arguments."""
    return make_station_hours()


def make_split(df: pd.DataFrame, seed: int) -> Splits:
    """Stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return Splits(train=train, val=val, test=test)


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES], df[TARGET]


def fingerprint(df: pd.DataFrame) -> str:
    """A hash of the rows (values and row numbers) and the column names."""
    digest = hashlib.sha256()
    digest.update(",".join(df.columns).encode())
    digest.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def summarize(splits: Splits) -> dict:
    """Facts about the data that go into the model card."""
    train = splits.train
    return {
        "fingerprint": fingerprint(train),
        "n_train": len(train),
        "n_val": len(splits.val),
        "n_test": len(splits.test),
        "positive_rate_train": round(float(train[TARGET].mean()), 4),
        "features": list(FEATURES),
        "ranges_train": {
            name: [float(train[name].min()), float(train[name].max())]
            for name in FEATURES
        },
        "capacities_train": sorted(int(c) for c in train["capacity"].unique()),
    }
