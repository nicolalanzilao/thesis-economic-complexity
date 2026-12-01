# Revealed Comparative Advantage metrics and Economic Complexity

Code and data for my master's thesis in Physics of Complex Systems (University of Turin, A.Y. 2025/2026):

**Studio dell'effetto delle metriche di Vantaggio Comparato sull'Economic Complexity**
*(The effect of Revealed Comparative Advantage metrics on Economic Complexity)*

Supervisor: Prof. Marco Pangallo · Co-supervisor: Dr. Lorenzo Costantini

📄 [Full thesis (Italian, PDF)](thesis/Tesi_magistrale_Nicola_Lanzilao.pdf)

---

## Overview

Economic Complexity infers the hidden capabilities of countries from the structure of the global trade network, modelled as a **bipartite country-product network**. A country is linked to a product when it has a *Revealed Comparative Advantage* (RCA) in it. The standard choice is the **Balassa index**, which uses exports only, suffers from a size bias and treats advantages and disadvantages asymmetrically.

This project studies how replacing Balassa with **six alternative RCA metrics** (from Stellian et al., 2024) changes the network and the output of three complexity algorithms:

| RCA metric | Type | Idea |
|---|---|---|
| Balassa (benchmark) | gross | export share of a product vs its share in world exports |
| $WB^k$, $WB^j$ | gross | Balassa normalised by product / country averages |
| $B_2$, Michaely, RC | net | include imports (trade balance, export vs import shares) |
| $CTB^w$ | net | contribution of a product to the country's trade balance |

Complexity algorithms: **ECI/PCI** (spectral formulation of the Method of Reflections), **Fitness/Quality** and **GENEPY**.

The analysis covers **BACI** (CEPII) trade data, HS92 at 6 digits (~5,000 products), **1995–2024**.

## Main findings

- **$CTB^w$ and $WB^j$ are structurally unreliable.** $CTB^w$ activates ~43% of all possible links (vs ~11% for Balassa), mostly "spurious" advantages of countries in trade deficit in products they do not export at all. $WB^j$ flattens the diversity-ubiquity relation.
- **Net metrics ($B_2$, Michaely, RC) look better on standard benchmarks.** Their country rankings are as stable as Balassa's, and their product rankings agree more with the OECD R&D intensity of products (for PCI they beat Balassa in 27–28 of 30 years).
- **…but they flood the network with spurious links.** Their networks are ~50% denser than Balassa's. The links they add are highly unstable: only ~50% survive from one year to the next, against ~80% for Balassa. They are also concentrated in small export flows. This inflation lowers the rarity of complex products and pushes high-tech products down the rankings.
- A promising direction is a **hybrid metric** combining imports with a Balassa-like global normalisation.

## Repository structure

```
├── data/
│   └── processed/            # inputs of the analysis (see "Data")
├── notebook/
│   └── comparative_analysis.ipynb   # Chapter 3 of the thesis: all the figures
├── src/
│   ├── config.py             # paths, file naming conventions, constants
│   ├── data_loader.py        # BACI / World Bank loading, loaders of the processed data
│   ├── rca_metrics.py        # the 7 RCA metrics
│   ├── bipartite.py          # operations on the country-product network
│   ├── complexity.py         # Method of Reflections, ECI/PCI, Fitness/Quality, GENEPY
│   ├── rankings.py           # ranking comparison, stability, correlation with R&D intensity
│   └── networks.py           # Product Space
├── thesis/
├── requirements.txt
└── README.md
```

## Data

`data/processed/` contains everything the notebook needs:

| Folder / file | Content |
|---|---|
| `trade_matrices/` | country x product export and import matrices, one pair per year |
| `binary_matrices/{metric}/` | binary country-product matrix of each RCA metric, per year |
| `complexity/{algorithm}/{metric}/` | ECI/PCI, Fitness/Quality, GENEPY scores per year |
| `product_rd_intensity.csv` | R&D intensity of each product (OECD taxonomy, Galindo-Rueda & Verger 2016) |

**Raw data are not included** because of their size. They are:
- [BACI](https://www.cepii.fr/DATA_DOWNLOAD/baci/doc/baci_webpage.html), HS92, version V202601;
- the World Bank population series.

Countries with total exports below 1,000 (thousand USD) or population below 1 million are excluded. Trade values are in **thousands of current USD**, as in BACI.

## How to run

```bash
git clone https://github.com/nicolalanzilao/thesis-economic-complexity.git
cd thesis-economic-complexity
pip install -r requirements.txt
jupyter notebook notebook/comparative_analysis.ipynb
```

The notebook imports the modules in `src/`; figures and tables are saved in a local `results/` folder. Each section states which thesis figures it reproduces.

## Known issues and differences from the thesis

While preparing this repository I found some issues in the thesis. They are corrected or flagged here:

1. **Units of trade values (Section 3.5.3, Fig. 3.34).** BACI values are in *thousands* of USD, but the thesis reads them as USD. The export volumes of the spurious links reported in the thesis must therefore be multiplied by 1,000. The notebook converts them to USD. The temporal instability of the spurious links (Fig. 3.33) does not depend on units and is unaffected. Their interpretation as "micro-exports", however, should be revisited.
2. **Correlation with R&D intensity (Section 3.3.3, Fig. 3.24).** R&D intensity is defined at sector level, so many products are tied. The thesis uses the *upper bound* of the Spearman correlation, breaking ties in the most favourable way, rather than the standard Spearman correlation. The notebook keeps this choice for consistency (`OPTIMIZE_TIES = True`); setting it to `False` gives the standard coefficient.
3. **Product Space backbone (Section 3.4).** In the code used for the thesis, links below the strong threshold were removed *before* computing the maximum spanning tree, so the tree had no effect. `src/networks.py` implements the intended method: maximum spanning tree on all proximities plus the strong links, as in Hidalgo et al. (2007). The Product Space graph (Fig. 3.25) is therefore not reproduced exactly.
4. **Year labels in Fig. 3.33.** Survival rates are labelled with the year of arrival $t$ (survival from $t-1$ to $t$), consistently with the other stability plots. The thesis figure is shifted by one year.

Notes on choices that differ from the thesis figures:
- The Spearman heatmaps are shown for a single reference year. The 1995–2024 average can be obtained with `rankings.mean_spearman_matrix`.
- $WB^k$ and $WB^j$ follow the definition of Table 2.1 of the thesis: the normalised index is compared with the same average used for normalisation.

## References

- Balassa, B. (1965). Trade liberalisation and "revealed" comparative advantage. *The Manchester School*.
- Hidalgo, C. A., Klinger, B., Barabási, A.-L., Hausmann, R. (2007). The product space conditions the development of nations. *Science*.
- Hidalgo, C. A., Hausmann, R. (2009). The building blocks of economic complexity. *PNAS*.
- Tacchella, A., Cristelli, M., Caldarelli, G., Gabrielli, A., Pietronero, L. (2012). A new metrics for countries' fitness and products' complexity. *Scientific Reports*.
- Mealy, P., Farmer, J. D., Teytelboym, A. (2019). Interpreting economic complexity. *Science Advances*.
- Sciarra, C., Chiarotti, G., Ridolfi, L., Laio, F. (2020). Reconciling contrasting views on economic complexity. *Nature Communications*.
- Stellian, R., Ojeda-Joya, J. N., Danna-Buitrago, J. P. (2024). Time stationarity, shape and ordinal ranking bias of RCA indexes. *Review of World Economics*.
- Gaulier, G., Zignago, S. (2010). BACI: International Trade Database at the Product-Level. *CEPII Working Paper*.

## Author

**Nicola Lanzilao** — MSc in Physics of Complex Systems, University of Turin
