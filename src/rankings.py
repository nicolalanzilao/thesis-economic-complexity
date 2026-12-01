"""
Comparison and temporal stability of complexity rankings across RCA metrics.

Scores are pandas Series indexed by country or product; a higher score means
a higher position in the ranking.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd


def spearman_matrix(scores: Dict[str, pd.Series]) -> pd.DataFrame:
    """
    Spearman correlation between the rankings produced by different RCA
    metrics in a single year, on the countries/products present in all of them.

    Parameters
    ----------
    scores : Dict[str, pd.Series]
        Metric -> scores of the year. The order of the metrics is kept in the output.

    Returns
    -------
    pd.DataFrame
        Spearman correlation matrix (metrics x metrics).
    """
    data = pd.concat(scores, axis=1).dropna()
    return data.corr(method="spearman").reindex(index=list(scores), columns=list(scores))


def mean_spearman_matrix(scores: Dict[str, Dict[int, pd.Series]]) -> pd.DataFrame:
    """
    Spearman correlation matrix (see spearman_matrix) computed year by year
    and then averaged over the years.

    Parameters
    ----------
    scores : Dict[str, Dict[int, pd.Series]]
        Metric -> (year -> scores). The order of the metrics is kept in the output.

    Returns
    -------
    pd.DataFrame
        Mean Spearman correlation matrix (metrics x metrics).
    """
    metrics = list(scores)
    years = sorted(set().union(*(set(by_year) for by_year in scores.values())))

    yearly = [
        spearman_matrix({m: scores[m][year] for m in metrics if year in scores[m]})
        for year in years
    ]

    mean_matrix = pd.concat(yearly).groupby(level=0).mean()
    return mean_matrix.reindex(index=metrics, columns=metrics)


def year_over_year_spearman(scores_by_year: Dict[int, pd.Series], min_size: int = 3) -> pd.Series:
    """
    Spearman correlation between the rankings of consecutive years (t-1 vs t),
    on the countries/products present in both years.

    Parameters
    ----------
    scores_by_year : Dict[int, pd.Series]
        Year -> scores.
    min_size : int, optional
        Minimum number of shared entities to compute the correlation, by default 3.

    Returns
    -------
    pd.Series
        Correlation indexed by year t (pairs with missing years are skipped).
    """
    rho = {}
    for year in sorted(scores_by_year):
        if year - 1 not in scores_by_year:
            continue
        aligned = pd.concat([scores_by_year[year - 1], scores_by_year[year]], axis=1, join="inner").dropna()
        if len(aligned) >= min_size:
            rho[year] = aligned.iloc[:, 0].corr(aligned.iloc[:, 1], method="spearman")
    return pd.Series(rho, name="spearman_yoy", dtype=float)


def top_bottom_survival(
    previous: pd.Series, current: pd.Series, fraction: float = 0.10, min_size: int = 3
) -> Optional[Dict[str, float]]:
    """
    Share of the entities in the top (bottom) fraction of the ranking at
    t-1 that are still in the top (bottom) fraction at t.

    Parameters
    ----------
    previous, current : pd.Series
        Scores at t-1 and at t.
    fraction : float, optional
        Size of the top and bottom groups as a fraction of the ranking at t-1,
        by default 0.10.
    min_size : int, optional
        Minimum group size; smaller rankings return None. By default 3.

    Returns
    -------
    Dict[str, float] or None
        {'top': survival %, 'bottom': survival %}.
    """
    previous = previous.dropna().sort_values(ascending=False)
    current = current.dropna().sort_values(ascending=False)

    n = int(len(previous) * fraction)
    if n < min_size:
        return None

    top = len(set(previous.index[:n]) & set(current.index[:n])) / n * 100
    bottom = len(set(previous.index[-n:]) & set(current.index[-n:])) / n * 100
    return {"top": top, "bottom": bottom}


def survival_by_year(
    scores_by_year: Dict[int, pd.Series], fraction: float = 0.10, min_size: int = 3
) -> pd.DataFrame:
    """
    Top/bottom survival for every pair of consecutive years.

    Parameters
    ----------
    scores_by_year : Dict[int, pd.Series]
        Year -> scores.
    fraction, min_size
        See top_bottom_survival.

    Returns
    -------
    pd.DataFrame
        Columns ['year', 'top', 'bottom'], one row per year t.
    """
    rows = []
    for year in sorted(scores_by_year):
        if year - 1 not in scores_by_year:
            continue
        survival = top_bottom_survival(scores_by_year[year - 1], scores_by_year[year], fraction, min_size)
        if survival is not None:
            rows.append({"year": year, **survival})
    return pd.DataFrame(rows, columns=["year", "top", "bottom"])


def difference_vs_baseline(table: pd.DataFrame, baseline: str = "Balassa") -> pd.DataFrame:
    """
    Difference between each column of a table and a baseline column.

    Parameters
    ----------
    table : pd.DataFrame
        One column per RCA metric (e.g. one row per year).
    baseline : str, optional
        Reference column, by default 'Balassa'.

    Returns
    -------
    pd.DataFrame
        table[metric] - table[baseline] for every metric except the baseline.
    """
    return table.drop(columns=baseline).sub(table[baseline], axis=0)


def survival_difference_vs_baseline(survival: pd.DataFrame, baseline: str = "Balassa") -> pd.DataFrame:
    """
    Year-by-year difference between the survival of each metric and that of a
    baseline metric.

    Parameters
    ----------
    survival : pd.DataFrame
        Columns ['metric', 'year', 'top', 'bottom'].
    baseline : str, optional
        Reference metric, by default 'Balassa'.

    Returns
    -------
    pd.DataFrame
        Long DataFrame with columns ['year', 'metric', 'group', 'difference'],
        where group is 'top' or 'bottom'; years missing for a metric or the
        baseline are dropped.
    """
    parts = []
    for group in ("top", "bottom"):
        pivot = survival.pivot(index="year", columns="metric", values=group)
        diff = difference_vs_baseline(pivot, baseline)
        long = diff.reset_index().melt(id_vars="year", var_name="metric", value_name="difference")
        long["group"] = group
        parts.append(long.dropna(subset=["difference"]))
    return pd.concat(parts, ignore_index=True)[["year", "metric", "group", "difference"]]


def tie_optimized_spearman(x: pd.Series, y: pd.Series) -> float:
    """
    Upper bound of the Spearman correlation between two variables with ties:
    tied values of each variable are ordered according to the other variable,
    so that ties are broken in the most favourable way, and the Pearson
    correlation of the resulting ranks is returned.

    Useful when one variable has many ties (e.g. R&D intensity, which is
    defined at the sector level and therefore shared by many products).

    Parameters
    ----------
    x, y : pd.Series
        Variables indexed by the same entities; only shared, non-missing
        entities are used.

    Returns
    -------
    float
        Tie-optimised Spearman correlation.
    """
    data = pd.concat({"x": x, "y": y}, axis=1, join="inner").dropna()

    rank_x = data.sort_values(by=["x", "y"])["x"].rank(method="first").sort_index()
    rank_y = data.sort_values(by=["y", "x"])["y"].rank(method="first").sort_index()

    return float(np.corrcoef(rank_x, rank_y)[0, 1])


def correlation_with_reference(
    scores_by_year: Dict[int, pd.Series],
    reference: pd.Series,
    optimize_ties: bool = False,
    min_size: int = 3,
) -> pd.Series:
    """
    Spearman correlation, year by year, between complexity scores and an
    external reference variable (e.g. the R&D intensity of the products).

    Parameters
    ----------
    scores_by_year : Dict[int, pd.Series]
        Year -> scores.
    reference : pd.Series
        Reference variable, indexed like the scores.
    optimize_ties : bool, optional
        If True, use tie_optimized_spearman instead of the standard Spearman
        correlation (average ranks for ties). By default False.
    min_size : int, optional
        Minimum number of shared entities, by default 3.

    Returns
    -------
    pd.Series
        Correlation indexed by year.
    """
    rho = {}
    for year in sorted(scores_by_year):
        data = pd.concat({"reference": reference, "score": scores_by_year[year]}, axis=1, join="inner").dropna()
        if len(data) < min_size:
            continue
        if optimize_ties:
            rho[year] = tie_optimized_spearman(data["reference"], data["score"])
        else:
            rho[year] = data["reference"].corr(data["score"], method="spearman")
    return pd.Series(rho, name="spearman", dtype=float)
