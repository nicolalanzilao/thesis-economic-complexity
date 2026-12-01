"""
Revealed Comparative Advantage (RCA) metrics.

Every metric returns the binary country-product adjacency matrix M and the
continuous values of the index. Rows are countries, columns are products.
Notation follows Stellian et al. (2024): X = exports, M = imports.
"""

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

RCAResult = Tuple[pd.DataFrame, pd.DataFrame]


def _balassa(trade_matrix: pd.DataFrame) -> pd.DataFrame:
    """Continuous Balassa index of a trade matrix (exports or imports)."""
    country_share = trade_matrix.div(trade_matrix.sum(axis=1), axis=0)
    world_share = trade_matrix.sum(axis=0) / trade_matrix.values.sum()
    return country_share.div(world_share, axis=1)


def calculate_balassa_index(export_matrix: pd.DataFrame) -> RCAResult:
    """
    Standard Balassa index: B_ik = (X_ik / X_i.) / (X_.k / X_..).
    A link is active when B_ik >= 1.

    Parameters
    ----------
    export_matrix : pd.DataFrame
        Country-product export matrix.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and B (continuous Balassa values).
    """
    balassa_index = _balassa(export_matrix)
    adjacency_matrix = (balassa_index >= 1).astype(int)
    return adjacency_matrix, balassa_index


def calculate_wb_k(export_matrix: pd.DataFrame) -> RCAResult:
    """
    Product Weighted Balassa WB^k: the Balassa index normalised by the mean
    of B over the products of each country (row mean). As in the thesis
    (Table 2.1), the same row mean is used as threshold: the link is active
    when WB^k_ik > mean_l(B_il).

    Parameters
    ----------
    export_matrix : pd.DataFrame
        Country-product export matrix.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and WB^k (continuous values).
    """
    _, balassa_index = calculate_balassa_index(export_matrix)

    country_mean = balassa_index.mean(axis=1)
    wb_k_metric = balassa_index.div(country_mean, axis=0)

    adjacency_matrix = wb_k_metric.gt(country_mean, axis=0).astype(int)
    return adjacency_matrix, wb_k_metric


def calculate_wb_j(export_matrix: pd.DataFrame) -> RCAResult:
    """
    Country Weighted Balassa WB^j: the Balassa index normalised by the mean
    of B over the countries exporting each product (column mean). As in the
    thesis (Table 2.1), the same column mean is used as threshold: the link
    is active when WB^j_ik > mean_j(B_jk).

    Parameters
    ----------
    export_matrix : pd.DataFrame
        Country-product export matrix.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and WB^j (continuous values).
    """
    _, balassa_index = calculate_balassa_index(export_matrix)

    product_mean = balassa_index.mean(axis=0)
    wb_j_metric = balassa_index.div(product_mean, axis=1)

    adjacency_matrix = wb_j_metric.gt(product_mean, axis=1).astype(int)
    return adjacency_matrix, wb_j_metric


def calculate_b2(export_matrix: pd.DataFrame, import_matrix: pd.DataFrame) -> RCAResult:
    """
    Balassa net of imports B_2 = (X_ik - M_ik) / (X_ik + M_ik), in [-1, 1].
    A link is active when B_2 > 0; pairs with no trade get 0.

    Parameters
    ----------
    export_matrix, import_matrix : pd.DataFrame
        Country-product export and import matrices.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and B_2 (continuous values).
    """
    numerator = export_matrix - import_matrix
    denominator = export_matrix + import_matrix
    b2_metric = (numerator / denominator).fillna(0)

    adjacency_matrix = (b2_metric > 0).astype(int)
    return adjacency_matrix, b2_metric


def calculate_michaely(export_matrix: pd.DataFrame, import_matrix: pd.DataFrame) -> RCAResult:
    """
    Michaely index: X_ik / X_i. - M_ik / M_i. (export share minus import share).
    A link is active when the index is > 0.

    Parameters
    ----------
    export_matrix, import_matrix : pd.DataFrame
        Country-product export and import matrices.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and the continuous Michaely values.
    """
    export_share = export_matrix.div(export_matrix.sum(axis=1), axis=0)
    import_share = import_matrix.div(import_matrix.sum(axis=1), axis=0)

    michaely_metric = (export_share - import_share).fillna(0)

    adjacency_matrix = (michaely_metric > 0).astype(int)
    return adjacency_matrix, michaely_metric


def calculate_rc(export_matrix: pd.DataFrame, import_matrix: pd.DataFrame) -> RCAResult:
    """
    Log approximation of the net Balassa index (RC):
    (B_X - 1) / (B_X + 1) - (B_M - 1) / (B_M + 1), in [-2, 2],
    where B_X and B_M are the Balassa indices of exports and imports.
    A link is active when RC > 0.

    Parameters
    ----------
    export_matrix, import_matrix : pd.DataFrame
        Country-product export and import matrices.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and RC (continuous values).
    """
    b_exp = _balassa(export_matrix)
    b_imp = _balassa(import_matrix)

    rc_metric = (b_exp - 1) / (b_exp + 1) - (b_imp - 1) / (b_imp + 1)

    adjacency_matrix = (rc_metric > 0).astype(int)
    return adjacency_matrix, rc_metric


def calculate_ctbw(export_matrix: pd.DataFrame, import_matrix: pd.DataFrame) -> RCAResult:
    """
    Weighted Contribution to the Trade Balance CTB^w: actual trade balance of
    the country-product pair minus the balance expected from the country's
    total balance and the product's weight in world trade, normalised by
    world trade. A link is active when CTB^w > 0.

    Parameters
    ----------
    export_matrix, import_matrix : pd.DataFrame
        Country-product export and import matrices.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and CTB^w (continuous values).
    """
    world_trade = export_matrix.values.sum() + import_matrix.values.sum()
    product_weight = (export_matrix.sum(axis=0) + import_matrix.sum(axis=0)) / world_trade

    pair_balance = export_matrix - import_matrix
    country_balance = export_matrix.sum(axis=1) - import_matrix.sum(axis=1)

    expected_balance = pd.DataFrame(
        np.outer(country_balance, product_weight),
        index=country_balance.index,
        columns=product_weight.index,
    )

    ctbw_metric = ((pair_balance - expected_balance) / world_trade).fillna(0)

    adjacency_matrix = (ctbw_metric > 0).astype(int)
    return adjacency_matrix, ctbw_metric


# Metric name (as in config.RCA_METRICS) -> (function, needs import data)
RCA_FUNCTIONS: Dict[str, Tuple[Callable[..., RCAResult], bool]] = {
    "Balassa": (calculate_balassa_index, False),
    "WBk": (calculate_wb_k, False),
    "WBj": (calculate_wb_j, False),
    "Michaely": (calculate_michaely, True),
    "RC": (calculate_rc, True),
    "B2": (calculate_b2, True),
    "CTBw": (calculate_ctbw, True),
}


def compute_rca(
    metric: str,
    export_matrix: pd.DataFrame,
    import_matrix: Optional[pd.DataFrame] = None,
) -> RCAResult:
    """
    Computes an RCA metric by name.

    Parameters
    ----------
    metric : str
        One of 'Balassa', 'WBk', 'WBj', 'Michaely', 'RC', 'B2', 'CTBw'.
    export_matrix : pd.DataFrame
        Country-product export matrix.
    import_matrix : pd.DataFrame, optional
        Country-product import matrix, required by the net metrics.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        M (binary adjacency matrix) and the continuous values of the metric.
    """
    if metric not in RCA_FUNCTIONS:
        raise ValueError(f"Unknown RCA metric '{metric}'. Expected one of: {', '.join(RCA_FUNCTIONS)}")

    function, needs_imports = RCA_FUNCTIONS[metric]
    if not needs_imports:
        return function(export_matrix)
    if import_matrix is None:
        raise ValueError(f"The {metric} metric requires the import matrix.")
    return function(export_matrix, import_matrix)
