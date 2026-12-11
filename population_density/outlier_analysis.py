import numpy as np
from scipy.stats import pearsonr, spearmanr

from data_loader import (
    load_municipalities,
    load_population_density,
    load_population,
    load_infections,
)
from data_processing import (
    match_municipalities,
    match_values,
    aggregate_values,
    calculate_rate,
)


def main(year=2022):
    # Load data.
    municipalities = load_municipalities()
    density_names, density = load_population_density(year)
    population_names, population = load_population(year)
    infection_names, infections = load_infections(year)

    # Match municipalities.
    matched = match_municipalities(
        municipalities, density_names, population_names, infection_names
    )

    density = match_values(matched, density_names, density)
    population = match_values(matched, population_names, population)
    infections = aggregate_values(matched, infection_names, infections)
    rates = calculate_rate(infections, population)

    # Remove invalid values.
    mask = np.isfinite(density) & np.isfinite(rates)
    density, rates = density[mask], rates[mask]

    print(f"\nSensitivity analysis ({year})")

    # Exclude increasingly large proportions of high-density municipalities.
    for percentile in [100, 99, 95, 90]:
        threshold = np.percentile(density, percentile)
        mask = density <= threshold

        x, y = density[mask], rates[mask]

        if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
            continue

        pearson = pearsonr(x, y)
        spearman = spearmanr(x, y)

        print(
            f"Top {100 - percentile}% excluded: "
            f"n={len(x)}, "
            f"Excluded={len(density) - len(x)}, "
            f"Pearson={pearson.statistic:.3f}, "
            f"Spearman={spearman.statistic:.3f}"
        )


if __name__ == "__main__":
    main()
