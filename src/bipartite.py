"""
Structural operations on the binary country-product (bipartite) network.
"""

from typing import Set, Tuple

import numpy as np
import pandas as pd


def remove_empty_nodes(adjacency_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Removes countries (rows) and products (columns) without any link.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product matrix (M).

    Returns
    -------
    pd.DataFrame
        The matrix restricted to countries and products with at least one link.
    """
    rows = adjacency_matrix.sum(axis=1) > 0
    cols = adjacency_matrix.sum(axis=0) > 0
    return adjacency_matrix.loc[rows, cols]


def align_matrices(
    matrix_a: pd.DataFrame, matrix_b: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Removes empty nodes from two binary matrices and restricts both to the
    countries and products they have in common.

    Parameters
    ----------
    matrix_a, matrix_b : pd.DataFrame
        Binary country-product matrices (e.g. built with two RCA metrics).

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        The two matrices with the same index and columns, in the same order.
    """
    matrix_a = remove_empty_nodes(matrix_a)
    matrix_b = remove_empty_nodes(matrix_b)

    countries = matrix_a.index.intersection(matrix_b.index)
    products = matrix_a.columns.intersection(matrix_b.columns)

    return matrix_a.loc[countries, products], matrix_b.loc[countries, products]


def network_density(adjacency_matrix: pd.DataFrame) -> float:
    """
    Density of the bipartite network: share of active links over all possible
    country-product pairs, in percent.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product matrix (M), including empty rows and columns.

    Returns
    -------
    float
        Network density (%).
    """
    n_possible = adjacency_matrix.shape[0] * adjacency_matrix.shape[1]
    if n_possible == 0:
        return 0.0
    n_active = int((adjacency_matrix.values > 0).sum())
    return n_active / n_possible * 100


def count_spurious_links(export_matrix: pd.DataFrame, adjacency_matrix: pd.DataFrame) -> pd.Series:
    """
    Counts, for each country, the "spurious" comparative advantages: links
    activated by an RCA metric (M_cp = 1) for products the country does not
    export at all (X_cp = 0).

    Parameters
    ----------
    export_matrix : pd.DataFrame
        Country-product export values.
    adjacency_matrix : pd.DataFrame
        Binary country-product matrix (M) built with an RCA metric.

    Returns
    -------
    pd.Series
        Number of spurious links per country, computed on the countries and
        products shared by the two matrices.
    """
    exports, links = export_matrix.align(adjacency_matrix, join="inner")
    return ((exports == 0) & (links == 1)).sum(axis=1)


def added_link_export_values(
    export_matrix: pd.DataFrame, baseline_matrix: pd.DataFrame, adjacency_matrix: pd.DataFrame
) -> np.ndarray:
    """
    Export values of the links activated by an RCA metric but not by a
    baseline metric (e.g. links with M_net = 1 and M_Balassa = 0).

    Parameters
    ----------
    export_matrix : pd.DataFrame
        Country-product export values.
    baseline_matrix : pd.DataFrame
        Binary matrix of the baseline metric (e.g. Balassa).
    adjacency_matrix : pd.DataFrame
        Binary matrix of the metric under study.

    Returns
    -------
    np.ndarray
        Positive export values of the added links, computed on the countries
        and products shared by the three matrices.
    """
    countries = export_matrix.index.intersection(baseline_matrix.index).intersection(adjacency_matrix.index)
    products = export_matrix.columns.intersection(baseline_matrix.columns).intersection(adjacency_matrix.columns)

    exports = export_matrix.loc[countries, products].to_numpy(dtype=float)
    added = (baseline_matrix.loc[countries, products].to_numpy() == 0) & (
        adjacency_matrix.loc[countries, products].to_numpy() == 1
    )

    values = exports[added]
    return values[np.isfinite(values) & (values > 0)]


def active_links(adjacency_matrix: pd.DataFrame) -> Set[Tuple[str, str]]:
    """
    Set of the active links (country, product) of a binary matrix.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product matrix (M).

    Returns
    -------
    Set[Tuple[str, str]]
        Pairs (country, product) with M_cp > 0.
    """
    rows, cols = np.nonzero(adjacency_matrix.to_numpy() > 0)
    countries = adjacency_matrix.index.astype(str)
    products = adjacency_matrix.columns.astype(str)
    return set(zip(countries[rows], products[cols]))


def link_survival_rate(previous_links: Set[Tuple[str, str]], current_links: Set[Tuple[str, str]]) -> float:
    """
    Share of the links active at t-1 that are still active at t, in percent.

    Parameters
    ----------
    previous_links, current_links : set of (country, product)
        Active links at t-1 and at t (e.g. from active_links).

    Returns
    -------
    float
        Survival rate (%), NaN if there are no links at t-1.
    """
    if not previous_links:
        return float("nan")
    return len(previous_links & current_links) / len(previous_links) * 100
