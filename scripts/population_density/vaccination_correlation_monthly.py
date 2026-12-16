import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, linregress, t

from data_loader import (
    load_municipalities,
    load_population_density,
    load_population,
    load_infections,
    load_monthly_vaccination,
)
from data_processing import (
    match_municipalities,
    match_values,
    aggregate_values,
    calculate_rate,
)


def partial_correlation(x, y, control):
    # Remove the linear relationship with the control variable.
    x_fit = linregress(control, x)
    y_fit = linregress(control, y)

    x_residuals = x - (x_fit.intercept + x_fit.slope * control)
    y_residuals = y - (y_fit.intercept + y_fit.slope * control)

    if np.std(x_residuals) == 0 or np.std(y_residuals) == 0:
        return np.nan, np.nan

    correlation = pearsonr(x_residuals, y_residuals).statistic

    # Calculate the partial correlation p-value.
    n = len(x)

    if abs(correlation) >= 1:
        return correlation, 0.0

    t_value = correlation * np.sqrt((n - 3) / (1 - correlation**2))

    p_value = 2 * t.sf(abs(t_value), n - 3)

    return correlation, p_value


def main(year=2022):
    # Load data.
    municipalities = load_municipalities()
    density_names, density = load_population_density(year)

    months = range(1, 13)

    correlations = []
    adjusted_correlations = []

    for month in months:
        # Load monthly data.
        population_names, population = load_population(year, month)
        infection_names, infections = load_infections(year, month)
        vaccination_names, vaccination = load_monthly_vaccination(year, month)

        # Match municipalities.
        matched = match_municipalities(
            municipalities,
            density_names,
            population_names,
            infection_names,
            vaccination_names,
        )

        matched_density = match_values(matched, density_names, density)
        population = match_values(matched, population_names, population)
        infections = aggregate_values(matched, infection_names, infections)
        vaccination = match_values(matched, vaccination_names, vaccination)

        # Calculate infection rates.
        infection_rate = calculate_rate(infections, population)

        # Remove invalid values.
        valid = np.isfinite(matched_density)
        valid &= np.isfinite(infection_rate)
        valid &= np.isfinite(vaccination)
        valid &= matched_density > 0

        matched_density = matched_density[valid]
        infection_rate = infection_rate[valid]
        vaccination = vaccination[valid]

        # Check sufficient variation.
        if (
            len(matched_density) < 4
            or np.std(matched_density) == 0
            or np.std(infection_rate) == 0
        ):
            correlations.append(np.nan)
            adjusted_correlations.append(np.nan)

            print(f"Month {month}: insufficient data or variation")
            continue

        # Calculate original correlation.
        pearson = pearsonr(matched_density, infection_rate)

        # Calculate vaccination-adjusted correlation.
        adjusted = np.nan
        p_value = np.nan

        if np.std(vaccination) > 0:
            adjusted, p_value = partial_correlation(
                matched_density,
                infection_rate,
                vaccination,
            )

        correlations.append(pearson.statistic)
        adjusted_correlations.append(adjusted)

        # Print results.
        print(f"\nMonth {month}")
        print(f"Municipalities: {len(matched_density)}")
        print(f"Pearson r: {pearson.statistic:.3f}")
        print(f"Pearson p: {pearson.pvalue:.4e}")
        print(f"Adjusted r: {adjusted:.3f}")
        print(f"Adjusted p: {p_value:.4e}")

    # Plot results.
    plt.figure()

    plt.plot(
        months,
        correlations,
        marker="o",
        label="Pearson r",
    )
    plt.plot(
        months,
        adjusted_correlations,
        marker="o",
        label="Vaccination-adjusted r",
    )

    plt.axhline(0, color="gray", linestyle="--")
    plt.xticks(months)
    plt.ylim(-1, 1)

    plt.xlabel("Month")
    plt.ylabel("Correlation coefficient")
    plt.title(f"Monthly vaccination-adjusted correlation ({year})")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        f"figures/vaccination_correlation_monthly_{year}.png",
        dpi=300,
    )
    plt.show()


if __name__ == "__main__":
    main()
