from pathlib import Path

import dataset_overview
import deaths_overview
import density_distribution
import correlation
import correlation_monthly
import correlation_provinces
import correlation_growth
import monthly_comparisons
import outlier_analysis
import vaccination_correlation_monthly
import multiple_regression
import multiple_regression_deaths


def main():
    year = 2021

    Path("figures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    # Dataset overview.
    dataset_overview.main(year)
    deaths_overview.main()
    density_distribution.main(year)

    # Correlation analysis.
    correlation.main(year)
    correlation_monthly.main(year)
    correlation_provinces.main(year)
    correlation_growth.main(year)
    monthly_comparisons.main(year)

    # Sensitivity analysis.
    outlier_analysis.main(year)

    # Adjusted analysis.
    vaccination_correlation_monthly.main(year)
    multiple_regression.main(year)
    multiple_regression_deaths.main(year)


if __name__ == "__main__":
    main()
