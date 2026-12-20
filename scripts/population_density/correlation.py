import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr, linregress, t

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
    infection_rate = calculate_rate(infections, population)

    # Remove invalid values.
    mask = np.isfinite(density) & np.isfinite(infection_rate)
    density = density[mask]
    infection_rate = infection_rate[mask]

    if len(density) < 4 or np.std(density) == 0 or np.std(infection_rate) == 0:
        raise ValueError("Insufficient variation or data for correlation")

    # Calculate correlations and linear regression.
    pearson = pearsonr(density, infection_rate)
    spearman = spearmanr(density, infection_rate)
    regression = linregress(density, infection_rate)

    ci = pearson.confidence_interval(0.95)
    r_squared = regression.rvalue**2
    t_critical = t.ppf(0.975, len(density) - 2)
    slope_ci = t_critical * regression.stderr

    # Print statistical results.
    print(f"Municipalities: {len(density)}")
    print(f"Pearson correlation: {pearson.statistic:.3f}")
    print(f"Pearson p-value: {pearson.pvalue:.3e}")
    print(f"Pearson 95% CI: [{ci.low:.3f}, {ci.high:.3f}]")
    print(f"Spearman correlation: {spearman.statistic:.3f}")
    print(f"Spearman p-value: {spearman.pvalue:.3e}")
    print(f"Regression slope: {regression.slope:.3f}")
    print(
        f"Slope 95% CI: [{regression.slope - slope_ci:.3f}, {regression.slope + slope_ci:.3f}]"
    )
    print(f"R²: {r_squared:.3f}")

    # Regression line.
    x = np.linspace(density.min(), density.max(), 200)
    y = regression.slope * x + regression.intercept

    # Calculate confidence band.
    residuals = infection_rate - (
        regression.slope * density + regression.intercept
    )
    residual_std = np.sqrt(np.sum(residuals**2) / (len(density) - 2))
    standard_error = residual_std * np.sqrt(
        1 / len(density)
        + (x - density.mean()) ** 2 / np.sum((density - density.mean()) ** 2)
    )
    confidence_band = t_critical * standard_error

    # Plot results.
    plt.figure()
    plt.scatter(density, infection_rate, alpha=0.6)
    plt.plot(
        x,
        y,
        color="red",
        label=(
            f"Pearson r = {pearson.statistic:.3f}\n"
            f"95% CI = [{ci.low:.3f}, {ci.high:.3f}]\n"
            f"Spearman rho = {spearman.statistic:.3f}\n"
            f"R² = {r_squared:.3f}\n"
            f"Pearson p = {pearson.pvalue:.3e}"
        ),
    )

    plt.fill_between(
        x,
        y - confidence_band,
        y + confidence_band,
        color="red",
        alpha=0.15,
        label="95% confidence band",
    )

    plt.xlabel("Population density (inhabitants/km²)")
    plt.ylabel("Reported infections per 100,000 inhabitants")
    plt.title(f"Population density vs. infection rate ({year})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/correlation_{year}.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
