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


def load_municipalities():
    df = pd.read_csv("data/gemeenten.csv", sep=";")

    return df["Gemeentenaam"].str.strip().dropna().unique()


def load_population_density(year):
    df = pd.read_csv("data/bevolkingsdichtheid.csv", sep=";")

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

    df = pd.read_csv("data/bevolking.csv", sep=";")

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

    df1 = pd.read_csv("data/besmettingen_03102021.csv", sep=";")
    df2 = pd.read_csv("data/besmettingen.csv", sep=";")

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


def load_vaccination(year):
    df = pd.read_csv(
        "data/COVID-19_vaccinatiegraad_per_gemeente_per_week_leeftijd.csv",
        sep=";",
        low_memory=False,
    )

    column = "Coverage_primary_completed"

    df["Date_of_statistics"] = pd.to_datetime(
        df["Date_of_statistics"], errors="coerce"
    )

    df = df[df["Region_level"] == "Gemeente"]
    df = df[df["Age_group"] == "12+"]
    df = df[df["Date_of_statistics"].dt.year == year].copy()

    df[column] = df[column].replace({"<=5": 2.5, ">=95": 97.5})
    df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Region_name", column])
    df = df[df[column].between(0, 100)]

    df["Region_name"] = df["Region_name"].str.strip()
    df = df.groupby("Region_name", as_index=False)[column].mean()

    municipalities = df["Region_name"].to_numpy()
    vaccination = df[column].to_numpy()

    return municipalities, vaccination


def load_income(year):
    df = pd.read_csv(
        "data/70072ned_SelectieZonderStatSymbol_20261201115800.csv",
        sep=";",
        decimal=",",
    )

    column = (
        "Inkomen en vermogen/"
        "Inkomen van particuliere huishoudens/"
        "Gemiddeld gestandaardiseerd inkomen/"
        "Particuliere huishoudens excl. studenten (1 000 euro)"
    )

    df = df[df["Perioden"] == year].copy()

    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["Regio's", column])
    df = df[df[column] > 0]

    municipalities = df["Regio's"].str.strip().to_numpy()
    income = df[column].to_numpy()

    return municipalities, income


def load_age(year):
    df = pd.read_csv(
        "data/70072ned_SelectieZonderStatSymbol_20261216184833.csv",
        sep=";",
    )

    columns = [
        column for column in df.columns if "/Leeftijdsgroepen/" in column
    ]

    df = df[df["Perioden"] == year].copy()

    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Regio's", *columns])
    df = df[(df[columns] >= 0).all(axis=1)]
    df = df[df[columns].sum(axis=1) > 0]

    municipalities = df["Regio's"].str.strip().to_numpy()
    age = df[columns].to_numpy()

    # Convert age groups to percentages.
    age = age / age.sum(axis=1, keepdims=True) * 100

    return municipalities, age


def load_monthly_vaccination(year, month):
    df = pd.read_csv(
        "data/COVID-19_vaccinatiegraad_per_gemeente_per_week_leeftijd.csv",
        sep=";",
        low_memory=False,
    )

    column = "Coverage_primary_completed"
    period = pd.Timestamp(year, month, 1)

    df["Date_of_statistics"] = pd.to_datetime(
        df["Date_of_statistics"], errors="coerce"
    )

    df = df[df["Region_level"] == "Gemeente"]
    df = df[df["Age_group"] == "12+"]
    df = df[df["Date_of_statistics"] < period].copy()

    # Select the latest reporting week before the month.
    latest = df["Date_of_statistics"].max()
    df = df[df["Date_of_statistics"] == latest].copy()

    df[column] = df[column].replace({"<=5": 2.5, ">=95": 97.5})
    df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Region_name", column])
    df = df[df[column].between(0, 100)]

    df["Region_name"] = df["Region_name"].str.strip()
    df = df.groupby("Region_name", as_index=False)[column].mean()

    municipalities = df["Region_name"].to_numpy()
    vaccination = df[column].to_numpy()

    return municipalities, vaccination
