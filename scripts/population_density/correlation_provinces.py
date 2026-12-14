import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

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


PATH = "../../graphs/population_density/"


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

    # Match municipalities to provinces.
    regions = pd.read_csv("data/gemeenten.csv", sep=";")
    regions["Gemeentenaam"] = regions["Gemeentenaam"].str.strip()

    provinces = (
        regions.set_index("Gemeentenaam")["Provincienaam"]
        .reindex(matched)
        .to_numpy()
    )

    fig, ax = plt.subplots()

    # Calculate correlation per province.
    for province in sorted(pd.Series(provinces).dropna().unique()):
        mask = (
            (provinces == province) & np.isfinite(density) & np.isfinite(rates)
        )

        x, y = density[mask], rates[mask]

        if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
            continue

        result = pearsonr(x, y)
        r = result.statistic
        ci = result.confidence_interval(0.95)

        print(
            f"{province}: "
            f"n={len(x)}, "
            f"r={r:.3f}, "
            f"p={result.pvalue:.3e}, "
            f"95% CI=[{ci.low:.3f}, {ci.high:.3f}]"
        )

        ax.errorbar(
            r,
            province,
            xerr=[[r - ci.low], [ci.high - r]],
            fmt="o",
            color="tab:blue",
            capsize=4,
        )

    # Plot provincial correlations.
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Pearson r (95% confidence interval)")
    ax.set_title(f"Pearson correlation per province ({year})")

    fig.tight_layout()
    fig.savefig(PATH + f"pearson_provinces_{year}.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
