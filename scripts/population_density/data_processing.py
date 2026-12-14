import numpy as np


def match_municipalities(municipalities, *datasets):
    matched = np.unique(municipalities)

    for dataset in datasets:
        matched = np.intersect1d(matched, dataset)

    return matched


def match_values(matched, municipalities, values):
    return np.array(
        [
            values[municipalities == municipality].item()
            for municipality in matched
        ]
    )


def aggregate_values(matched, municipalities, values):
    return np.array(
        [
            np.sum(values[municipalities == municipality])
            for municipality in matched
        ]
    )


def calculate_rate(values, population, scale=100_000):
    return (
        np.divide(
            values,
            population,
            out=np.full(values.shape, np.nan, dtype=float),
            where=population > 0,
        )
        * scale
    )
