import correlation
import correlation_monthly
import correlation_provinces
import monthly_comparisons
import density_distribution
import outlier_analysis


def main():
    year = 2021

    density_distribution.main(year)
    correlation.main(year)
    correlation_monthly.main(year)
    correlation_provinces.main(year)
    monthly_comparisons.main(year)
    outlier_analysis.main(year)


if __name__ == "__main__":
    main()
