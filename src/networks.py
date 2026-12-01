"""
Product Space (Hidalgo et al., 2007): proximity matrix, network backbone and
layout.
"""

import pickle
from pathlib import Path
from typing import Iterable, List, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree

import config
from bipartite import remove_empty_nodes
from data_loader import load_binary_matrix


def compute_product_space_proximity(
    adjacency_matrix: pd.DataFrame, noise_threshold: float = 0.10
) -> Tuple[np.ndarray, List[str]]:
    """
    Computes the Product Space proximity matrix phi_ij = C_ij / max(k_i, k_j),
    where C = M^T M counts the countries with an advantage in both products
    and k is the ubiquity. Proximities below the noise threshold are set to 0.

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product matrix (M).
    noise_threshold : float, optional
        Proximities below this value are considered noise, by default 0.10.

    Returns
    -------
    Tuple[np.ndarray, List[str]]
        The proximity matrix (zero diagonal) and the product codes in the same order.
    """
    m = remove_empty_nodes(adjacency_matrix)
    m_val = m.values

    co_exports = m_val.T @ m_val
    product_ubiquity = m_val.sum(axis=0)
    max_ubiquity = np.maximum(product_ubiquity[:, None], product_ubiquity[None, :])

    proximity_matrix = co_exports / max_ubiquity
    np.fill_diagonal(proximity_matrix, 0)
    proximity_matrix[proximity_matrix < noise_threshold] = 0

    return proximity_matrix, m.columns.tolist()


def proximity_values(adjacency_matrix: pd.DataFrame) -> np.ndarray:
    """
    All the non-zero proximities phi_ij between pairs of distinct products,
    with no noise threshold (one value per pair, i < j).

    Parameters
    ----------
    adjacency_matrix : pd.DataFrame
        Binary country-product matrix (M).

    Returns
    -------
    np.ndarray
        1D array of the positive proximity values.
    """
    proximity_matrix, _ = compute_product_space_proximity(adjacency_matrix, noise_threshold=0.0)
    values = proximity_matrix[np.triu_indices(proximity_matrix.shape[0], k=1)]
    return values[values > 0]


def generate_product_space_graph(
    proximity_matrix: np.ndarray,
    product_names: List[str],
    strong_threshold: float = 0.65,
) -> nx.Graph:
    """
    Builds the Product Space backbone: the Maximum Spanning Tree of the
    proximity network plus all the links with proximity above the strong
    threshold. Returns the largest connected component.

    Parameters
    ----------
    proximity_matrix : np.ndarray
        Proximity matrix (e.g. from compute_product_space_proximity).
    product_names : List[str]
        Product codes in the order of the matrix rows and columns.
    strong_threshold : float, optional
        Links with proximity >= this value are added to the tree, by default 0.65.

    Returns
    -------
    nx.Graph
        Largest connected component, with the proximity as 'weight' of the links.
    """
    # Maximum spanning tree = minimum spanning tree on the distance 1 - phi
    # (a tiny offset keeps phi = 1 links, since zeros mean "no link")
    distance = np.where(proximity_matrix > 0, 1.0 - proximity_matrix + 1e-9, 0.0)
    mst = minimum_spanning_tree(sp.csr_matrix(distance)).tocoo()

    rows_strong, cols_strong = np.nonzero(np.triu(proximity_matrix >= strong_threshold, k=1))

    graph = nx.Graph()
    graph.add_nodes_from(product_names)
    for i, j in zip(np.concatenate([mst.row, rows_strong]), np.concatenate([mst.col, cols_strong])):
        graph.add_edge(product_names[i], product_names[j], weight=float(proximity_matrix[i, j]))

    graph.remove_nodes_from(list(nx.isolates(graph)))

    largest_component = max(nx.connected_components(graph), key=len)
    return graph.subgraph(largest_component).copy()


def build_and_save_product_spaces(
    metrics: Iterable[str],
    year: int,
    output_dir: Union[str, Path] = config.PRODUCT_SPACE_DIR,
    noise_threshold: float = 0.10,
    strong_threshold: float = 0.65,
    seed: int = 42,
) -> None:
    """
    Builds the Product Space of each RCA metric for a year, computes a spring
    layout and saves graph and node positions as pickle files.

    Parameters
    ----------
    metrics : iterable of str
        RCA metrics, as in config.RCA_METRICS.
    year : int
        Reference year.
    output_dir : str or Path, optional
        Output folder, by default config.PRODUCT_SPACE_DIR.
    noise_threshold, strong_threshold : float, optional
        See compute_product_space_proximity and generate_product_space_graph.
    seed : int, optional
        Random seed of the layout, by default 42.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for metric in metrics:
        print(f"Processing metric: {metric}")

        matrix_path = config.binary_matrix_path(metric, year)
        if not matrix_path.exists():
            print(f"[Error] File not found: {matrix_path}")
            continue

        adjacency_matrix = load_binary_matrix(metric, year)
        proximity_matrix, product_names = compute_product_space_proximity(adjacency_matrix, noise_threshold)
        graph = generate_product_space_graph(proximity_matrix, product_names, strong_threshold)
        print(f"Network generated: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges.")

        print("Computing spring layout...")
        positions = nx.spring_layout(graph, k=0.5, iterations=500, scale=10, weight=None, seed=seed)

        with open(output_dir / f"product_space_{metric}_{year}.pkl", "wb") as f:
            pickle.dump(graph, f)
        with open(output_dir / f"layout_{metric}_{year}.pkl", "wb") as f:
            pickle.dump(positions, f)

        print(f"Metric {metric} completed and saved.\n")
