import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_municipalities, load_population_density
from data_processing import match_municipalities, match_values


PATH = "../../graphs/population_density/"


def main(year=2022):
    # Load and match municipalities.
    municipalities = load_municipalities()
    names, density = load_population_density(year)

    matched = match_municipalities(municipalities, names)
    density = match_values(matched, names, density)

    # Calculate descriptive statistics.
    mean = np.mean(density)
    median = np.median(density)

    print(f"Municipalities: {len(density)}")
    print(f"Mean density: {mean:.2f}")
    print(f"Median density: {median:.2f}")
    print(f"Standard deviation: {np.std(density):.2f}")
    print(f"Minimum density: {density.min():.2f}")
    print(f"Maximum density: {density.max():.2f}")

    # Plot density distribution.
    plt.figure()
    plt.hist(density, bins=30)

    plt.axvline(mean, color="red", linestyle="--", label=f"Mean: {mean:.0f}")
    plt.axvline(
        median, color="green", linestyle="--", label=f"Median: {median:.0f}"
    )

    plt.xlabel("Population density (inhabitants/km²)")
    plt.ylabel("Number of municipalities")
    plt.title(f"Distribution of population densities ({year})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PATH + f"density_distribution_{year}.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
