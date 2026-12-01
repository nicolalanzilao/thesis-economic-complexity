"""
Project configuration: directory layout, file naming conventions and
constants shared by the analysis code.

All paths are relative to the repository root, so the project runs on any
machine without editing this file.
"""

from pathlib import Path

# =============================================================================
# Directory layout
# =============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

TRADE_MATRICES_DIR = PROCESSED_DATA_DIR / "trade_matrices"
BINARY_MATRICES_DIR = PROCESSED_DATA_DIR / "binary_matrices"
COMPLEXITY_DIR = PROCESSED_DATA_DIR / "complexity"
PRODUCT_SPACE_DIR = PROCESSED_DATA_DIR / "product_space"

RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# =============================================================================
# Raw data
# =============================================================================
BACI_VERSION = "V202601"
# BACI trade values (v) are in thousands of current USD: multiply by this to get USD
BACI_VALUE_TO_USD = 1_000
BACI_ZIP = RAW_DATA_DIR / f"BACI_HS92_{BACI_VERSION}.zip"
COUNTRY_CODES_FILE = RAW_DATA_DIR / f"country_codes_{BACI_VERSION}.csv"
POPULATION_FILE = RAW_DATA_DIR / "world_bank_population.csv"

# R&D intensity of each HS92 product (OECD taxonomy, Galindo-Rueda & Verger 2016)
RD_INTENSITY_FILE = PROCESSED_DATA_DIR / "product_rd_intensity.csv"

# =============================================================================
# Analysis constants
# =============================================================================
YEARS = range(1995, 2025)

RCA_METRICS = ("Balassa", "WBk", "WBj", "Michaely", "RC", "B2", "CTBw")

# LaTeX labels used in the figures
METRIC_LABELS = {
    "Balassa": "Balassa",
    "WBk": r"$WB^k$",
    "WBj": r"$WB^j$",
    "Michaely": r"$M_{michaely}$",
    "RC": "RC",
    "B2": r"$B_2$",
    "CTBw": r"$CTB^w$",
}

# Complexity algorithm -> (country score, product score)
COMPLEXITY_SCORES = {
    "ECI": ("ECI", "PCI"),
    "Fitness": ("Fitness", "Quality"),
    "Genepy": ("Genepy_C", "Genepy_P"),
}
PRODUCT_SCORES = {product for _, product in COMPLEXITY_SCORES.values()}

# Length of HS92 product codes (6 digits, zero-padded)
PRODUCT_CODE_LENGTH = 6


# =============================================================================
# File naming conventions
# =============================================================================
def _check(value: str, allowed, name: str) -> None:
    if value not in allowed:
        raise ValueError(f"Unknown {name} '{value}'. Expected one of: {', '.join(allowed)}")


def trade_matrix_path(flow: str, year: int) -> Path:
    """Path of the country-product trade matrix ('exports' or 'imports') for a year."""
    _check(flow, ("exports", "imports"), "trade flow")
    return TRADE_MATRICES_DIR / f"{flow}_{year}.csv"


def binary_matrix_path(metric: str, year: int) -> Path:
    """Path of the binary country-product matrix built with an RCA metric."""
    _check(metric, RCA_METRICS, "RCA metric")
    return BINARY_MATRICES_DIR / metric / f"{metric}_{year}.csv"


def complexity_scores_path(metric: str, algorithm: str, score: str, year: int) -> Path:
    """Path of the complexity scores (e.g. ECI, Quality) for an RCA metric and a year."""
    _check(metric, RCA_METRICS, "RCA metric")
    _check(algorithm, tuple(COMPLEXITY_SCORES), "complexity algorithm")
    _check(score, COMPLEXITY_SCORES[algorithm], f"score for {algorithm}")
    return COMPLEXITY_DIR / algorithm / metric / f"{score}_{year}.csv"
