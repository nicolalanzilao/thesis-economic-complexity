"""
Economic Complexity algorithms on the binary country-product matrix:
Method of Reflections, ECI/PCI, Fitness/Quality and GENEPY.
"""

from typing import Tuple

import numpy as np
import pandas as pd

from bipartite import remove_empty_nodes


def _z_score(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std()


def method_of_reflections(adjacency_matrix: pd.DataFrame, n_iterations: int = 1) -> Tuple[pd.Series, pd.Series]:
    """
    Computes country and product variables with the Method of Reflections
    (Hidalgo & Hausmann, 2009).

    At each iteration N >= 1:
        k_{c,N} = (1 / k_{c,0}) * sum_p M_cp * k_{p,N-1}
        k_{p,N} = (1 / k_{p,0}) * sum_c M_cp * k_{c,N-1}
    where k_{c,0} is the diversity of country c and k_{p,0} the ubiquity of product p.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product adjacency matrix.
    n_iterations : int, optional
        Number of reflections N, by default 1. With N = 1, k_{c,1} is the average
        ubiquity of the products exported by each country.

    Returns
    -------
    Tuple[pd.Series, pd.Series]
        k_{c,N} (indexed by country) and k_{p,N} (indexed by product).
    """
    m = remove_empty_nodes(adjacency_matrix)

    country_diversity = m.sum(axis=1)
    product_ubiquity = m.sum(axis=0)

    kc = country_diversity.astype(float)
    kp = product_ubiquity.astype(float)

    for _ in range(n_iterations):
        kc_next = m.dot(kp) / country_diversity
        kp_next = m.T.dot(kc) / product_ubiquity

        kc, kp = kc_next, kp_next

    return kc, kp


def calculate_eci(adjacency_matrix: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Computes the Economic Complexity Index (ECI) and the Product Complexity
    Index (PCI) with the spectral formulation of Mealy et al. (2019): the ECI
    is the eigenvector of the second largest eigenvalue of
    M_tilde = D^-1 M U^-1 M^T.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product adjacency matrix.

    Returns
    -------
    Tuple[pd.Series, pd.Series]
        Z-scored ECI (by country) and PCI (by product). The sign is chosen so
        that the ECI is positively correlated with diversity.
    """
    m = remove_empty_nodes(adjacency_matrix)

    country_diversity = m.sum(axis=1).values
    product_ubiquity = m.sum(axis=0).values

    d_inv = np.diag(1.0 / country_diversity)
    u_inv = np.diag(1.0 / product_ubiquity)

    m_val = m.values
    m_tilde = d_inv @ m_val @ u_inv @ m_val.T

    eigenvalues, eigenvectors = np.linalg.eig(m_tilde)
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)

    idx = eigenvalues.argsort()[::-1]
    eci_raw = eigenvectors[:, idx[1]]

    if np.corrcoef(eci_raw, country_diversity)[0, 1] < 0:
        eci_raw = -eci_raw

    pci_raw = u_inv @ m_val.T @ eci_raw

    eci = pd.Series(eci_raw, index=m.index)
    pci = pd.Series(pci_raw, index=m.columns)

    return _z_score(eci), _z_score(pci)


def calculate_fitness(adjacency_matrix: pd.DataFrame, n_iterations: int = 100) -> Tuple[pd.Series, pd.Series]:
    """
    Computes country Fitness and product Quality with the non-linear map of
    Tacchella et al. (2012):
        F_c = sum_p M_cp Q_p,    Q_p = 1 / sum_c M_cp (1 / F_c),
    normalising both by their mean at every iteration.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product adjacency matrix.
    n_iterations : int, optional
        Number of iterations of the map, by default 100.

    Returns
    -------
    Tuple[pd.Series, pd.Series]
        Fitness (by country) and Quality (by product).
    """
    m = remove_empty_nodes(adjacency_matrix)

    fitness = pd.Series(1.0, index=m.index)
    quality = pd.Series(1.0, index=m.columns)

    for _ in range(n_iterations):
        fitness_tilde = m.dot(quality)
        quality_tilde = 1.0 / m.T.dot(1.0 / fitness)

        fitness = fitness_tilde / fitness_tilde.mean()
        quality = quality_tilde / quality_tilde.mean()

    return fitness, quality


def calculate_genepy(adjacency_matrix: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Computes the GENEPY index of countries and products (Sciarra et al., 2020)
    from the two leading eigenvectors of the proximity matrix N = W W^T, with
    W_cp = M_cp / (k_c k'_p) and k'_p = sum_c M_cp / k_c.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product adjacency matrix.

    Returns
    -------
    Tuple[pd.Series, pd.Series]
        Z-scored GENEPY of countries and of products.
    """
    m = remove_empty_nodes(adjacency_matrix)

    country_diversity = m.sum(axis=1)
    product_ubiquity_weighted = m.div(country_diversity, axis=0).sum(axis=0)

    w = m.div(country_diversity, axis=0).div(product_ubiquity_weighted, axis=1)
    n = w.dot(w.T).to_numpy(copy=True)  # writable copy (read-only under pandas copy-on-write)

    np.fill_diagonal(n, 0)

    eigenvalues, eigenvectors = np.linalg.eigh(n)

    l1, l2 = eigenvalues[-1], eigenvalues[-2]
    x1, x2 = eigenvectors[:, -1], eigenvectors[:, -2]

    genepy_country_raw = (l1 * x1**2 + l2 * x2**2) ** 2 + 2 * (l1**2 * x1**2 + l2**2 * x2**2)

    y1 = (w.T.values @ x1) / np.sqrt(l1)
    y2 = (w.T.values @ x2) / np.sqrt(l2)

    genepy_product_raw = (l1 * y1**2 + l2 * y2**2) ** 2 + 2 * (l1**2 * y1**2 + l2**2 * y2**2)

    genepy_c = pd.Series(genepy_country_raw, index=m.index)
    genepy_p = pd.Series(genepy_product_raw, index=m.columns)

    return _z_score(genepy_c), _z_score(genepy_p)
