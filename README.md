# FC-MAPPO: Fairness-Constrained Multi-Agent PPO for Joint Dynamic Pricing and VM Placement in Multi-Cloud Systems

This repository contains the research manuscript and executable Jupyter notebook for **FC-MAPPO**, a fairness-constrained multi-agent reinforcement-learning framework for joint dynamic pricing and virtual-machine (VM) placement across heterogeneous cloud providers.

> **Primary implementation:** [`FC_MAPPO_multicloud.ipynb`](FC_MAPPO_multicloud.ipynb)  
> **Research manuscript:** [`FC-MAPPO.docx`](FC-MAPPO.docx)

The notebook is the executable research artifact. It includes the workload pipeline, simulator, learning algorithms, baselines, experiment protocol, statistical analysis, and figure/table generation.

---

## 1. Research overview

### 1.1 Problem

The framework studies a multi-cloud control problem in which heterogeneous providers jointly determine:

1. **Dynamic prices** for multiple resource dimensions.
2. **VM placement/admission** decisions for newly arriving requests.
3. **Tenant service fairness** under multidimensional capacity constraints.

The decisions are coupled. Prices influence whether a tenant accepts a provider's quote, while placement decisions determine subsequent provider occupancy and capacity pressure. Each VM request is indivisible and is assigned to at most one provider or rejected.

### 1.2 Proposed method

FC-MAPPO is a cooperative multi-agent proximal-policy optimization method with:

- A shared provider actor with a 128–128 Tanh state encoder.
- A bounded stochastic Beta pricing head.
- A request encoder and price-conditioned placement-fusion head.
- Coordinated categorical placement with sequential multidimensional feasibility masking.
- Centralized reward and fairness critics during training.
- Provider-local observations for policy execution.
- A projected primal-dual update that adapts the fairness multiplier.
- A tenant-starvation constraint kept separate from the operational reward.

The fairness mechanism targets the fraction of starved tenants rather than relying solely on an aggregate equality statistic. The manuscript explains why Jain's index can remain relatively stable while individual tenants receive zero service.

### 1.3 Workload and environment

The notebook is configured around the Microsoft Azure VM Packing Trace 2020. Its preprocessing pipeline:

- Retrieves the trace archive automatically when it is not already present.
- Loads VM allocation and VM-type information from SQLite.
- Removes records with missing/negative start times and unknown VM types.
- Converts the workload to 24-minute decision intervals over a 14-day horizon.
- Uses chronological training, validation, and test intervals.
- Builds a contested evaluation subset of tenants with multiple VM requests.

The simulator models four heterogeneous providers and five resource dimensions:

| Resource | Meaning |
|---|---|
| CPU | Compute capacity |
| MEM | Memory capacity |
| SSD | Solid-state storage |
| HDD | Hard-disk storage |
| NIC | Network-interface capacity |

The simulated market includes provider operating costs, bounded prices, price-sensitive quote acceptance, latency/SLA effects, and admission-time tariff locking. The notebook asserts the accounting identity between total tenant expenditure and provider revenue.

**Important distinction:** workload records are trace-derived; provider economics and quote-acceptance behaviour are simulator assumptions. The results therefore characterize the trace-driven simulator, not a directly observed commercial cloud marketplace.

---

## 2. Repository structure

```text
FC-MAPPO-GitHub/
├── FC_MAPPO_multicloud.ipynb   # Complete executable implementation and experiments
├── FC-MAPPO.docx               # Research manuscript
├── README.md                   # This documentation
├── requirements.txt            # Python dependency list
├── .gitignore                  # Excludes generated data, caches and figures
└── CITATION.cff                # Citation metadata
```

### Generated at runtime

The notebook creates the following directories in its working directory:

```text
azure_packing_trace/   # Downloaded/extracted trace data
fcmappo_results/       # Run caches, tables and per-seed results
fcmappo_figures/       # Generated plots
```

These are runtime outputs and are intentionally excluded from the source repository by `.gitignore`. The raw Azure trace is not redistributed in this repository; the notebook downloads it from the public dataset endpoint when required.

---

## 3. Requirements

- Python 3.9 or newer (Python 3.10/3.11 recommended).
- Jupyter Notebook or JupyterLab, or Google Colab.
- CPU runtime supported; the implementation explicitly selects CPU execution.
- Internet access for the first-time Azure trace download.
- Sufficient disk space for the downloaded trace, extracted SQLite data, run caches and generated figures.

### Python dependencies

The notebook also contains an installation cell that attempts to install missing packages. For a local environment, install the dependencies explicitly:

```bash
python -m venv .venv
```

Activate the environment:

**Linux/macOS**
```bash
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Run the experiments

### Option A — Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `FC_MAPPO_multicloud.ipynb`, or place it in Google Drive and open it from Drive.
3. Select a CPU runtime. A GPU is not required by this implementation.
4. Run the notebook cells from top to bottom.
5. Allow the trace download and preprocessing cell to complete.
6. Inspect the generated tables and figures in the notebook output.

The notebook uses `/content` as its base directory when it detects Google Colab. Its data, result and figure directories are therefore created under `/content`.

### Option B — Local Jupyter

From the repository directory:

```bash
jupyter lab
```

Open `FC_MAPPO_multicloud.ipynb` and execute all cells in order.

The notebook uses the current working directory as its base directory outside Colab. Run it with the repository root as the working directory so the generated directories remain organized alongside the notebook.

### Option C — Jupyter Notebook

```bash
jupyter notebook FC_MAPPO_multicloud.ipynb
```

Execute all cells in order.

---

## 5. Experiment profiles

The notebook supports three execution profiles. Set the `FCMAPPO_PROFILE` environment variable **before starting the Jupyter kernel**, or edit the `PROFILE` assignment in the notebook's configuration cell.

| Profile | Training iterations | Main seeds | Purpose |
|---|---:|---:|---|
| `smoke` | 4 | 2 | Verify that the pipeline and training loop execute |
| `quick` | 40 | 3 | Reduced experiment for development/debugging |
| `full` | 250 | 5 | Full protocol configured in the notebook |

The notebook defaults to `full`.

### Linux/macOS example

```bash
FCMAPPO_PROFILE=smoke jupyter lab
```

### Windows PowerShell example

```powershell
$env:FCMAPPO_PROFILE = "smoke"
jupyter lab
```

### Synthetic-data mode

For a quick pipeline check without downloading the Azure trace:

**Linux/macOS**
```bash
FCMAPPO_SYNTH=1 FCMAPPO_PROFILE=smoke jupyter lab
```

**Windows PowerShell**
```powershell
$env:FCMAPPO_SYNTH = "1"
$env:FCMAPPO_PROFILE = "smoke"
jupyter lab
```

Synthetic mode uses a trace-shaped synthetic workload. It is useful for software validation only and **must not be presented as a reproduction of the Azure-trace experiments**.

### Runtime expectations

The notebook's introductory documentation estimates approximately 1.5–3 hours for the `full` profile and approximately 15–25 minutes for `quick` on a Colab CPU runtime. Actual execution time depends on CPU allocation, data download speed, package versions and cache state. The `smoke` profile is intended as a short execution check, not a statistically meaningful experiment.

---

## 6. Reproducibility and caching

The notebook uses explicit random seeds and stores completed runs under `fcmappo_results/`. The `RESUME` configuration is enabled by default, allowing the notebook to reuse cached runs and resume work after an interrupted session.

For a clean rerun:

1. Stop the notebook kernel.
2. Back up any results that must be retained.
3. Remove the generated `fcmappo_results/` directory.
4. Restart the kernel and execute the notebook from the beginning.

Do not mix cached results generated with different profiles, configuration values, code revisions, or workload modes. Keep a copy of the exact notebook and configuration used for every reported experiment.

For publication-grade reproduction, record:
- Git commit hash.
- Python and package versions.
- Profile and all configuration values.
- Workload mode (Azure trace or synthetic).
- Seed list.
- Hardware/runtime details.
- Any modifications to the notebook.

---

## 7. Algorithms and baselines

The notebook implements the following methods:

| Method | Description |
|---|---|
| Static-Proportional | Non-learned static price and capacity-proportional placement heuristic |
| Heuristic-Dynamic | Utilization-indexed pricing and least-loaded feasible-provider placement |
| IPPO | Independent PPO learners without a centralized reward critic |
| MADDPG | Multi-agent deterministic policy-gradient baseline |
| MAPPO | Centralized-critic PPO without the fairness constraint |
| RF-MAPPO | MAPPO with a fixed reward-shaped fairness coefficient |
| FC-MAPPO | Proposed adaptive primal-dual starvation-constrained MAPPO |

It also includes oracle-style fairness-first and profit-first allocation policies for diagnostic comparisons, plus constrained variants used in ablation analysis.

---

## 8. Evaluation metrics

The notebook computes economic, resource, service and fairness outcomes. These include:

- System/provider profit.
- Tenant expenditure and provider revenue.
- Resource utilization and resource-wise load ratios.
- Request admission and rejection rates.
- Rejection decomposition (policy rejection, quote decline and capacity rejection).
- SLA/latency violation statistics.
- Tenant-level bottleneck resource satisfaction.
- Jain's fairness index.
- Zero-service tenant-interval count/fraction.
- Fifth-percentile tenant satisfaction (`q5`) as a lower-tail service metric.
- Discounted starvation constraint cost.
- Primal-dual multiplier trajectory.
- Paired seed-level differences, Wilcoxon signed-rank tests, Holm correction and paired bootstrap intervals.

The exact metric definitions and equations should be taken from the manuscript and implementation, rather than inferred from metric names alone.

---

## 9. Experiment and figure coverage

The notebook includes code for:

1. Workload characterization and temporal split.
2. Provider capacity/economic configuration.
3. Quote-acceptance model analysis (logistic and probit).
4. Training dynamics for learned methods.
5. Jain-index sensitivity to tenant starvation.
6. Worst-case tenant service by method.
7. Profit versus lower-tail fairness.
8. Tenant-satisfaction empirical CDF and lower-tail zoom.
9. Rejection decomposition.
10. Paired seed-level comparisons and confidence intervals.
11. Dynamic pricing behaviour under changing scarcity.
12. Fairness-constraint dynamics and dual convergence.
13. Starvation constraint versus Jain-shortfall constraint.
14. Fairness-budget sensitivity and profit–fairness frontier.
15. Adaptive versus fixed multiplier.
16. Rolling-origin evaluation.
17. Robustness to quote-acceptance misspecification and warm-start initialization.
18. Provider-level admission share and utilization.

Figures are saved as PNG files in `fcmappo_figures/`. Tables and run caches are written to `fcmappo_results/`; the final notebook section exports selected tables to an Excel workbook when `openpyxl` is available.

---

## 10. Interpreting the reported findings

The manuscript's central methodological argument is that an aggregate equality measure can fail to expose tenant starvation. It therefore uses an explicit tenant-starvation constraint with an adaptive dual variable.

The manuscript reports that, in the evaluated contested multi-VM-tenant regime, FC-MAPPO improves lower-tail tenant service relative to the learned unconstrained/reward-shaped baselines while maintaining statistically indistinguishable profit. It also explicitly states that the direction of the improvement is consistent across the evaluated seeds but is **not statistically significant at the five-seed scale**. Non-learned heuristics are competitive on tail fairness.

These qualifications are part of the research claims and should be retained in abstracts, conclusions, presentations and derivative publications. Do not describe the learned method as statistically superior based on the reported five-seed comparison.

---

## 11. Data source and responsible use

The notebook's default trace endpoint is the Azure Public Dataset VM Packing Trace 2020 archive:

- Dataset archive URL:  
  `https://azurepublicdatasettraces.blob.core.windows.net/azurepublicdatasetv2/azurevmallocation_dataset2020/AzurePackingTraceV1.zip`

The trace is downloaded on first use and extracted locally. Check the dataset provider's current terms, attribution requirements and access conditions before redistribution or commercial use. This repository does not bundle the trace archive.

The provider price, cost, latency and quote-acceptance models are configured within the simulator. They are not measured provider market data.

---

## 12. Troubleshooting

### Trace download fails

- Confirm that the runtime has internet access.
- Retry the first data-loading stage.
- Check whether the archive was partially downloaded; remove the incomplete archive in `azure_packing_trace/` before retrying.
- For a software-only execution check, enable synthetic mode. Do not use synthetic results as trace-based experimental evidence.

### Notebook runs out of memory or takes too long

- Start with `smoke` or `quick`.
- Use a CPU runtime with sufficient RAM and disk.
- Avoid running multiple full-profile kernels simultaneously.
- Preserve `fcmappo_results/` between sessions if you intend to resume.

### Missing Python package

```bash
pip install -r requirements.txt
```

Restart the kernel after installing packages.

### Results appear inconsistent

- Confirm that the same profile and seed list were used.
- Confirm that the workload mode is identical.
- Remove stale caches before changing configuration.
- Record the notebook revision and configuration with every experiment.

---

## 13. Limitations

The manuscript identifies the following limitations:

- The empirical comparison uses a reduced contested workload and five seeds for the headline evaluation.
- Improvements over learned baselines are directionally consistent but not statistically significant at this evaluation scale.
- Simple heuristics remain competitive on tenant-tail fairness.
- A systematic empirical scalability study over larger provider counts is not included.
- Provider economics and price-sensitive quote acceptance are simulated rather than observed from a live marketplace.

These limitations should accompany any interpretation of the experimental results.

---

## 14. Citation

If you use this implementation or adapt the methodology, cite the associated manuscript. Complete bibliographic metadata (authors, venue, year, DOI) should be added once finalized.

```text
Fairness-Constrained Multi-Agent Reinforcement Learning for Joint
Dynamic Pricing and Resource Allocation in Multi-Cloud Systems.
```

A `CITATION.cff` file is included as a minimal citation placeholder. Update it with the final author list and publication metadata before creating a public release.

---

## 15. GitHub publication

To publish this folder as a GitHub repository:

```bash
git init
git add README.md FC_MAPPO_multicloud.ipynb FC-MAPPO.docx requirements.txt .gitignore CITATION.cff
git commit -m "Initial release: FC-MAPPO implementation and manuscript"
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPOSITORY>.git
git push -u origin main
```

Replace `<USERNAME>` and `<REPOSITORY>` with the destination GitHub account and repository name.

Before making the repository public:
- Confirm that the manuscript may be publicly redistributed.
- Review the Azure trace terms and attribution requirements.
- Add final author/citation metadata.
- Consider adding a separate software license after deciding the intended reuse terms. No license is asserted by this package.
