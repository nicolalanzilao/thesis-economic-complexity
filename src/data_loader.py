"""
Loading of raw data (BACI trade flows, World Bank population) and of the
intermediate results saved by the pipeline (trade matrices, binary matrices,
complexity scores).

File locations and names are defined in config.py.
"""

import re
from pathlib import Path
from typing import Dict, IO, Iterable, Tuple, Union

import pandas as pd

import config

PathLike = Union[str, Path]


# =============================================================================
# Raw data
# =============================================================================
def load_world_bank_population(file_path: PathLike = config.POPULATION_FILE) -> pd.DataFrame:
    """
    Extracts historical population data from the World Bank dataset.

    Parameters
    ----------
    file_path : str or Path, optional
        Path to the World Bank CSV file, by default config.POPULATION_FILE.

    Returns
    -------
    pd.DataFrame
        Long DataFrame with columns ['Code', 'Year', 'Population'].
    """
    df = pd.read_csv(file_path, skiprows=4)

    year_columns = [col for col in df.columns if col.isdigit()]
    df = df[["Country Code"] + year_columns]

    df = df.melt(id_vars=["Country Code"], var_name="Year", value_name="Population")
    df = df.rename(columns={"Country Code": "Code"})
    df["Year"] = pd.to_numeric(df["Year"])

    return df


def year_from_baci_file_name(file_name: str) -> int:
    """
    Extracts the reference year from a BACI file name
    (e.g. 'BACI_HS92_Y1995_V202601.csv' -> 1995).
    """
    match = re.search(r"_Y(\d{4})", file_name)
    if match is None:
        raise ValueError(f"No year found in BACI file name '{file_name}'.")
    return int(match.group(1))


def load_and_filter_trade_data(
    file_content: Union[PathLike, IO],
    year: int,
    country_codes_path: PathLike = config.COUNTRY_CODES_FILE,
    population_path: PathLike = config.POPULATION_FILE,
    min_exports: float = 1000,
    min_population: float = 1_000_000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads one year of BACI bilateral trade data, builds the country-product
    export and import matrices and keeps only the countries above minimum
    export and population thresholds.

    Parameters
    ----------
    file_content : str, Path or file-like object
        The raw BACI trade data CSV (columns i, j, k, v). BACI trade values (v)
        are in thousands of current USD, and so are the returned matrices.
    year : int
        Reference year, used to select the population data.
    country_codes_path : str or Path, optional
        BACI country codes file (numeric code -> ISO3).
    population_path : str or Path, optional
        World Bank population file.
    min_exports : float, optional
        Minimum total exports required to keep a country, in the units of v
        (thousands of USD), by default 1000.
    min_population : float, optional
        Minimum population required to keep a country, by default 1,000,000.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Export and import matrices (countries x products, ISO3 x HS92 codes),
        restricted to the same countries and sorted.
    """
    data = pd.read_csv(file_content)
    data["k"] = data["k"].astype(str).str.zfill(config.PRODUCT_CODE_LENGTH)

    countries = pd.read_csv(country_codes_path)
    code_to_iso3 = dict(zip(countries["country_code"], countries["country_iso3"]))

    export_matrix = data.pivot_table(index="i", columns="k", values="v", aggfunc="sum", fill_value=0)
    export_matrix.index = export_matrix.index.map(code_to_iso3)

    totals = export_matrix.sum(axis=1).rename("Exports").to_frame()
    population = load_world_bank_population(population_path)
    population = population.loc[population["Year"] == year].set_index("Code")["Population"]
    totals["Population"] = population.reindex(totals.index)

    keep = (
        (totals["Exports"] > min_exports)
        & (totals["Population"] > min_population)
        & totals["Population"].notna()
    )
    export_matrix = export_matrix.loc[keep[keep].index]

    import_matrix = data.pivot_table(index="j", columns="k", values="v", aggfunc="sum", fill_value=0)
    import_matrix.index = import_matrix.index.map(code_to_iso3)
    import_matrix = import_matrix.loc[import_matrix.index.isin(export_matrix.index)]

    export_matrix = export_matrix.sort_index(axis=0).sort_index(axis=1)
    import_matrix = import_matrix.sort_index(axis=0).sort_index(axis=1)

    return export_matrix, import_matrix


def load_rd_intensity(file_path: PathLike = config.RD_INTENSITY_FILE) -> pd.Series:
    """
    Loads the R&D intensity assigned to each product (constant over time).

    Parameters
    ----------
    file_path : str or Path, optional
        CSV with the product code in the first column and the R&D intensity in
        the second, by default config.RD_INTENSITY_FILE.

    Returns
    -------
    pd.Series
        R&D intensity indexed by zero-padded HS92 product code, without missing values.
    """
    df = pd.read_csv(file_path, dtype={0: str})
    codes = df.iloc[:, 0].astype(str).str.zfill(config.PRODUCT_CODE_LENGTH)

    rd = pd.Series(df.iloc[:, 1].values, index=codes, name="RD_intensity")
    rd.index.name = "Product"
    return rd.dropna()


# =============================================================================
# Intermediate results
# =============================================================================
def load_trade_matrices(year: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the saved country-product export and import matrices of a year.

    Parameters
    ----------
    year : int
        Reference year.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Export and import matrices.
    """
    exports = pd.read_csv(config.trade_matrix_path("exports", year), index_col=0, dtype={0: str})
    imports = pd.read_csv(config.trade_matrix_path("imports", year), index_col=0, dtype={0: str})
    return exports, imports


def load_binary_matrix(metric: str, year: int) -> pd.DataFrame:
    """
    Loads the binary country-product matrix built with an RCA metric.

    Parameters
    ----------
    metric : str
        RCA metric, one of config.RCA_METRICS.
    year : int
        Reference year.

    Returns
    -------
    pd.DataFrame
        Binary matrix, countries as index and product codes as columns.
    """
    return pd.read_csv(config.binary_matrix_path(metric, year), index_col=0)


def load_complexity_scores(metric: str, algorithm: str, score: str, year: int) -> pd.Series:
    """
    Loads complexity scores (e.g. ECI, Quality) computed on the network of an
    RCA metric. The first column of the file is the country or product code,
    the second the score.

    Parameters
    ----------
    metric : str
        RCA metric, one of config.RCA_METRICS.
    algorithm : str
        Complexity algorithm, one of config.COMPLEXITY_SCORES.
    score : str
        Score to load, e.g. 'ECI' or 'PCI' for the 'ECI' algorithm.
    year : int
        Reference year.

    Returns
    -------
    pd.Series
        Scores indexed by country (ISO3) or product (zero-padded HS92 code),
        without missing values.
    """
    path = config.complexity_scores_path(metric, algorithm, score, year)
    df = pd.read_csv(path, dtype={0: str})

    ids = df.iloc[:, 0].astype(str)
    if score in config.PRODUCT_SCORES:
        ids = ids.str.zfill(config.PRODUCT_CODE_LENGTH)

    scores = pd.Series(df.iloc[:, 1].values, index=ids, name=score)
    scores.index.name = "Product" if score in config.PRODUCT_SCORES else "Country"
    return scores.dropna()


def load_complexity_scores_by_year(
    metric: str, algorithm: str, score: str, years: Iterable[int] = config.YEARS
) -> Dict[int, pd.Series]:
    """
    Loads the complexity scores of several years, skipping missing files.

    Parameters
    ----------
    metric, algorithm, score : str
        See load_complexity_scores.
    years : iterable of int, optional
        Years to load, by default config.YEARS.

    Returns
    -------
    Dict[int, pd.Series]
        Year -> scores, for the years whose file exists.
    """
    scores_by_year = {}
    for year in years:
        if config.complexity_scores_path(metric, algorithm, score, year).exists():
            scores_by_year[year] = load_complexity_scores(metric, algorithm, score, year)
    return scores_by_year
