import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t
from pathlib import Path
import pandas as pd

from data_loader import (
    load_municipalities,
    load_population_density,
    load_population,
    load_vaccination,
    load_income,
    load_age,
)
from data_processing import (
    match_municipalities,
    match_values,
    aggregate_values,
    calculate_rate,
)


def load_deaths(year, month=None):
    if month is not None and not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12")

    df1 = pd.read_csv("data/besmettingen_03102021.csv", sep=";")
    df2 = pd.read_csv("data/besmettingen.csv", sep=";")

    df = pd.concat([df1, df2], ignore_index=True)

    df["Date_of_publication"] = pd.to_datetime(
        df["Date_of_publication"], errors="coerce"
    )

    df["Deceased"] = pd.to_numeric(df["Deceased"], errors="coerce")

    df = df[df["Date_of_publication"].dt.year == year]

    if month is not None:
        df = df[df["Date_of_publication"].dt.month == month]

    df = df.dropna(subset=["Municipality_name", "Deceased"])

    municipalities = df["Municipality_name"].str.strip().to_numpy()
    deaths = df["Deceased"].to_numpy()

    return municipalities, deaths


def multiple_regression(X, y):
    n, k = X.shape

    if n <= k or np.linalg.matrix_rank(X) < k or np.std(y) == 0:
        raise ValueError("Insufficient data or variation for regression")

    coefficients = np.linalg.lstsq(X, y, rcond=None)[0]

    predicted = X @ coefficients
    residuals = y - predicted

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r_squared = 1 - ss_res / ss_tot
    adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k)

    # HC3 robust standard errors.
    inverse = np.linalg.inv(X.T @ X)
    leverage = np.sum((X @ inverse) * X, axis=1)

    weighted = X * (residuals / (1 - leverage))[:, None]
    covariance = inverse @ weighted.T @ weighted @ inverse

    standard_errors = np.sqrt(np.diag(covariance))
    t_values = coefficients / standard_errors
    p_values = 2 * t.sf(np.abs(t_values), n - k)

    # 95% confidence intervals.
    margin = t.ppf(0.975, n - k) * standard_errors

    return coefficients, p_values, margin, r_squared, adjusted_r_squared


def main(year=2022):
    # Load data.
    municipalities = load_municipalities()
    density_names, density = load_population_density(year)
    population_names, population = load_population(year)
    death_names, deaths = load_deaths(year)
    vaccination_names, vaccination = load_vaccination(year)
    income_names, income = load_income(year)
    age_names, age = load_age(year)

    # Match municipalities.
    matched = match_municipalities(
        municipalities,
        density_names,
        population_names,
        death_names,
        vaccination_names,
        income_names,
        age_names,
    )

    density = match_values(matched, density_names, density)
    population = match_values(matched, population_names, population)
    deaths = aggregate_values(matched, death_names, deaths)
    vaccination = match_values(matched, vaccination_names, vaccination)
    income = match_values(matched, income_names, income)

    age_0_14 = match_values(matched, age_names, age[:, 0])
    age_15_24 = match_values(matched, age_names, age[:, 1])
    age_45_64 = match_values(matched, age_names, age[:, 3])
    age_65_79 = match_values(matched, age_names, age[:, 4])
    age_80_plus = match_values(matched, age_names, age[:, 5])

    death_rate = calculate_rate(deaths, population)

    # Independent variables.
    # Age 25-44 is the reference group.
    X = np.column_stack(
        [
            np.ones(len(matched)),
            density / 1000,
            vaccination / 10,
            income / 10,
            age_0_14 / 10,
            age_15_24 / 10,
            age_45_64 / 10,
            age_65_79 / 10,
            age_80_plus / 10,
        ]
    )

    # Remove invalid values.
    valid = np.isfinite(X).all(axis=1)
    valid &= np.isfinite(death_rate)
    valid &= density > 0

    X = X[valid]
    y = death_rate[valid]

    # Multiple regression.
    coefficients, p_values, margin, r_squared, adjusted_r_squared = (
        multiple_regression(X, y)
    )

    # Regression without age composition.
    _, _, _, reduced_r_squared, _ = multiple_regression(X[:, :4], y)

    labels = [
        "Intercept",
        "Density (+1000/km²)",
        "Vaccination (+10 pp)",
        "Household income (+€10,000)",
        "Age 0-14 (+10 pp)",
        "Age 15-24 (+10 pp)",
        "Age 45-64 (+10 pp)",
        "Age 65-79 (+10 pp)",
        "Age 80+ (+10 pp)",
    ]

    # Print results.
    print(f"\nMultiple regression: deaths ({year})")
    print(f"Municipalities: {len(y)}")
    print(f"R²: {r_squared:.3f}")
    print(f"Adjusted R²: {adjusted_r_squared:.3f}")
    print(f"R² without age: {reduced_r_squared:.3f}")

    for label, coefficient, p_value, error in zip(
        labels, coefficients, p_values, margin
    ):
        print(
            f"{label}: "
            f"coefficient = {coefficient:.2f}, "
            f"p = {p_value:.4f}, "
            f"95% CI = [{coefficient - error:.2f}, "
            f"{coefficient + error:.2f}]"
        )

    # Plot results.
    positions = np.arange(len(labels) - 1)

    plt.figure()
    plt.errorbar(
        coefficients[1:],
        positions,
        xerr=margin[1:],
        fmt="o",
        capsize=4,
    )

    plt.yticks(positions, labels[1:])
    plt.gca().invert_yaxis()
    plt.axvline(0, linestyle="--")

    plt.xlabel("Change in reported deaths per 100,000 (95% CI)")
    plt.title(f"Multiple regression: deaths ({year})")
    plt.tight_layout()

    Path("results").mkdir(exist_ok=True)
    plt.savefig(f"results/multiple_regression_deaths_{year}.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main(2021)
    main(2022)
