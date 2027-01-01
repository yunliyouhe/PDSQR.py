# CTD-SQR and DP-CTD-SQR

Replication code for the simulations and real-data analyses in Sections 5.3–6.3. Each script runs independently. The default settings reproduce the experimental designs in the paper.

## Running the experiments

Use Python 3.12 and install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

| Section | Command | Main outputs |
| --- | --- | --- |
| 5.3 | `python PDQI_5_3.py` | Table 1 in `summary.csv` |
| 5.4 | `python PDQI_5_4.py` | Tables 2 and 3 in `table2.csv` and `table3.csv` |
| 5.5 | `python PDQI_5_5.py` | `pilot_screen.csv` and Figure 3 panels |
| 5.6 | `python PDQI_5_6.py` | Table 4 in `panel_A.csv` and `panel_B.csv`, plus `weak_signal.csv` |
| 5.7 | `python PDQI_5_7.py` | Figures 4–5, Table 5 in `fixed_N.csv` |
| 5.8 | `python PDQI_5_8.py` | Table 6 in `summary_ms.csv` and `communication.csv` |
| 6.1 | `python PDQI_6_1.py` | Beijing air quality, Table 7 in `paper_table.csv` |
| 6.2 | `python PDQI_6_2.py` | ACS wages, `Fig6.pdf` and Table 8 in `paper_table.csv` |
| 6.3 | `python PDQI_6_3.py` | Table 9 in `paper_table.csv` and all center choices in `center_losses.csv` |

Results go to a separate directory for each section, such as `results/5_4/run/`. Use `--out` to choose another directory or `--help` to see all options. Section 5.8 creates a new numbered directory for repeated benchmarks. Timing results depend on the computing environment.

For a short simulation, append `--quick` in Sections 5.3, 5.4 and 5.8 or `quick` in Sections 5.5–5.7. These runs use fewer replications and save results separately. Sections 5.3–5.7 accept `--workers` for parallel execution. Sections 5.5–5.7 also accept `--resume` to reuse completed settings.

For Table 1, multiply the `ESD`, `ASE0` and `ASE` columns by 100 to obtain the displayed units. Coverage is in percent. Tables 2–5 report 1,000 times the MSE.

## Public data

The simulations generate their own samples. The applications use the following public datasets.

- **Beijing** — Place the 12 original station CSV files from [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) in `data/beijing/`, or save the ZIP containing the station files as `data/beijing.zip`.
- **ACS** — Place the two US person files `psam_pusa.csv` and `psam_pusb.csv` from the [2019 ACS one-year PUMS](https://www.census.gov/programs-surveys/acs/microdata/documentation.2019.html) in `data/acs/`.

Sections 6.1 and 6.2 accept `--input`. Section 6.3 uses both datasets and accepts `--beijing` and `--acs`. All default locations are relative to the scripts.

The fixed seeds, repeated perturbations and nonprivate comparisons are for reproducibility on synthetic and public data. The per-release privacy budget does not cover the complete collection of outputs.
