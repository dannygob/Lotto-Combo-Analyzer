# 🧬 Lotto-Combo-Analyzer (React Edition)

> **A Scientific, Multi-Layer Analytical Framework for Lottery Combination Modeling and Research**
>
> *Version 1.1 — React SPA Research Edition*

## 🧩 Overview

**Lotto-Combo-Analyzer** has been rewritten as a high-performance **React + TypeScript + Vite SPA** with dark-mode styling and client-side analytical processing.

It provides a rich interface for researching historical lottery data, evaluating probabilistic models, examining combinatorial distributions, discovering co-occurrence patterns, and running simulation baselines.

---

## 🚀 Core Features

1. **📊 Loterías & Registro (Dashboard)**:
   - Dynamic registry of lottery games (e.g. Power Lotto 5/50, Euro Star 5/50 + 2/12, Lotto Clásico 6/49).
   - Real-time lottery creation, updating, and cascading deletion.
   - Pre-loaded with 1,580 historical draws from `data/lotto_history.csv`.

2. **📥 Ingesta CSV & Modelos (CSV Import & Schema Profiling)**:
   - Drag & drop or 1-click loading of historical draw CSVs.
   - Automatic format inspection: row count, range detection ($min \dots max$), and draw size detection.
   - Flexible column role mapping (Primary Pool, Bonus Pool, Date, Event ID, Session, Draw Time, Attributes, Ignored).
   - Ingestion and immediate calibration of predictive models.

3. **📅 Horarios & Sorteos (Schedules & Draws)**:
   - Next draw query with calculated countdown timer and applicable ruleset.
   - Historical draw viewer with formatted lottery balls, sums, parity ratios, and search filter.

4. **🔮 Predicción & Candidatos (Candidate Generation)**:
   - High-mass candidate subset generation using Dirichlet-smoothed marginal inclusion probabilities.
   - Ranked candidate combinations with scores and model-implied probabilities $P(\text{implied})$.
   - Interactive marginal probability grid highlighting hot and warm numbers.
   - Transparent scientific caution disclaimer.

5. **📊 Frecuencia (Number Frequencies)**:
   - Complete frequency table and bar chart for each ball in the active pool.
   - Z-score deviation against theoretical uniform distributions.
   - Hot and cold number badges.

6. **🌀 Clusters (K-Means Clustering)**:
   - Vector clustering of draws with configurable $k$ ($2 \dots 8$).
   - Cluster centroids, sizes, percentages, and mean sums.
   - Interactive Elbow Method chart (Inertia vs $k$) to diagnose optimal clustering.

7. **🔗 Reglas Asociación (Association Rules & Lift)**:
   - Frequent itemset mining (Apriori pattern co-occurrence).
   - Support, Confidence, and Lift metrics for number pairs.

8. **📈 Métricas Modelos (Model Metrics & Calibration)**:
   - Comparison of Uniform Baseline, Frequency Baseline, Transformer Encoder Sequence, Mixture Density Network (MDN), and Random Forest/XGBoost Ensemble.
   - Walk-forward metrics: Accuracy, Log-Loss, Brier Score, Expected Calibration Error (ECE).
   - Interactive Reliability / Calibration curve.

9. **🔢 Correlación (Correlation Matrix)**:
   - Pearson correlation heatmap between sorted draw positions.
   - Structural correlation analysis for non-replacement random draws.

10. **📊 Pools (Pool Metrics & Sum Distributions)**:
    - Multi-pool descriptive statistics (mean, median, standard deviation, theoretical limits).
    - Consecutive draw differential analysis (Up, Down, Same).
    - Sum distribution histogram.

11. **🌐 Multi-Language (i18n)**:
    - Native support for Spanish (`es`), English (`en`), French (`fr`), and German (`de`).

---

## 🛠️ Development & Build

```bash
# Install dependencies
npm install

# Start Vite dev server on port 3000
npm run dev

# Build for production
npm run build
```

---

## 🔬 Scientific Disclaimer

Per-number values are marginal inclusion estimates. Candidate combination probabilities are conditional model outputs and do not imply predictability in genuinely random draws. All features serve experimental research and statistical education.
