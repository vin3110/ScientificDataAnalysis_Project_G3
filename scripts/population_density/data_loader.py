import pandas as pd

MONTHS = [
    "januari",
    "februari",
    "maart",
    "april",
    "mei",
    "juni",
    "juli",
    "augustus",
    "september",
    "oktober",
    "november",
    "december",
]


PATH = "../../data/"


def load_municipalities():
    df = pd.read_csv(PATH + "gemeenten.csv", sep=";")

    return df["Gemeentenaam"].str.strip().dropna().unique()


def load_population_density(year):
    df = pd.read_csv(PATH + "bevolkingsdichtheid.csv", sep=";")

    column = (
        "Bevolking/Bevolkingssamenstelling op 1 januari/"
        "Bevolkingsdichtheid (aantal inwoners per km²)"
    )

    df = df[df["Perioden"] == year].copy()
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["Regio's", column])
    df = df[df[column] > 0]

    municipalities = df["Regio's"].str.strip().to_numpy()
    density = df[column].to_numpy()

    return municipalities, density


def load_population(year, month=1):
    if not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12")

    df = pd.read_csv(PATH + "bevolking.csv", sep=";")

    column = "Bevolking aan het begin van de periode (aantal)"
    period = f"{year} {MONTHS[month - 1]}"

    df = df[df["Perioden"] == period].copy()
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["Regio's", column])
    df = df[df[column] > 0]

    municipalities = df["Regio's"].str.strip().to_numpy()
    population = df[column].to_numpy()

    return municipalities, population


def load_infections(year, month=None):
    if month is not None and not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12")

    df1 = pd.read_csv(PATH + "besmettingen_03102021.csv", sep=";")
    df2 = pd.read_csv(PATH + "besmettingen.csv", sep=";")

    df = pd.concat([df1, df2], ignore_index=True)

    df["Date_of_publication"] = pd.to_datetime(
        df["Date_of_publication"], errors="coerce"
    )

    df["Total_reported"] = pd.to_numeric(df["Total_reported"], errors="coerce")

    df = df[df["Date_of_publication"].dt.year == year]

    if month is not None:
        df = df[df["Date_of_publication"].dt.month == month]

    df = df.dropna(subset=["Municipality_name", "Total_reported"])

    municipalities = df["Municipality_name"].str.strip().to_numpy()
    infections = df["Total_reported"].to_numpy()

    return municipalities, infections
