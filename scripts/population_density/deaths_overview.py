import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


def main():
    # Load reported deaths from both datasets.
    data = Path(__file__).resolve().parent / "data"
    df = pd.concat(
        [
            pd.read_csv(data / "besmettingen_03102021.csv", sep=";"),
            pd.read_csv(data / "besmettingen.csv", sep=";"),
        ],
        ignore_index=True,
    )

    df["Date_of_publication"] = pd.to_datetime(
        df["Date_of_publication"], errors="coerce"
    )
    df["Deceased"] = pd.to_numeric(df["Deceased"], errors="coerce")
    df = df.dropna(subset=["Date_of_publication", "Deceased"])
    df = df[df["Date_of_publication"].dt.year.isin([2021, 2022])]

    daily = df.groupby("Date_of_publication")["Deceased"].sum().sort_index()
    monthly = daily.resample("MS").sum()
    yearly = daily.groupby(daily.index.year).sum()

    output = Path(__file__).resolve().parent / "results" / "overview"
    output.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(daily.index, daily.values)
    plt.xlabel("Date of publication")
    plt.ylabel("Reported deaths")
    plt.title("Daily reported COVID-19 deaths (2021-2022)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output / "daily_deaths_2021_2022.png", dpi=300)
    plt.close()

    plt.figure()
    plt.bar(monthly.index.strftime("%Y-%m"), monthly.values)
    plt.xlabel("Month")
    plt.ylabel("Reported deaths")
    plt.title("Monthly reported COVID-19 deaths (2021-2022)")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(output / "monthly_deaths_2021_2022.png", dpi=300)
    plt.close()

    plt.figure()
    plt.bar(yearly.index.astype(str), yearly.values)
    plt.xlabel("Year")
    plt.ylabel("Reported deaths")
    plt.title("Annual reported COVID-19 deaths")
    plt.tight_layout()
    plt.savefig(output / "annual_deaths_2021_2022.png", dpi=300)
    plt.close()

    print(yearly.to_string())


if __name__ == "__main__":
    main()
