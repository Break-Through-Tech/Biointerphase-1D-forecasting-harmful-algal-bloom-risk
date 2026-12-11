# Biointerphase 1D: Forecasting Harmful Algal Bloom Risk

*Break Through Tech AI Studio | Fall 2026 | Host Company: Biointerphase*

### 👥 **Team Members**

| Name | GitHub Handle |
| --- | --- | 
| Anjola Fajemisin | Jolie-png |
| Adriana Caraeni | AdrianaCaraeni |  
| Chime Lhamo Gurung | chime08 |
| Amenuveve Tsetse | aktsetse |  |
| An Nguyen | thanhan1612 |  |

### Project Challenge Advisor: Mia Maksin, Biointerphase  
### Project Coach: Eric Bayless, Break Through Tech
---

## 🎯 **Project Highlights**

- Developed machine learning models to forecast red tide risk in Sarasota Bay, Florida, 7 and 14 days ahead.
- Explored seven public environmental datasets and built a daily forecasting table with 64 features for the initial bloom-level models.
- Developed a logistic regression bloom onset model that warned of 6 out of 8 new blooms with its 7-day forecast in the scored years.
- Achieved a 7-day onset ROC-AUC of 0.779 and average precision of 0.314, compared with 0.078 for the seasonal baseline, in time-ordered cross-validation.
- Improved early-warning ROC-AUC from 0.854 to 0.900 at the 7-day horizon through regional training and longer algae-history features.
- Created a prototype bloom-risk summary reporting risk, trend, main drivers, and data freshness to support early preparation and mitigation planning.

---

## 👩🏽‍💻 **Setup and Installation**

The project was developed in Python using Google Colab. The notebook contains the complete data preparation, training, evaluation, and reporting workflow.

### 1. Clone the repository

```bash
git clone https://github.com/Break-Through-Tech/Biointerphase-1D-forecasting-harmful-algal-bloom-risk.git
cd Biointerphase-1D-forecasting-harmful-algal-bloom-risk
```

Repository access may be required.

### 2. Open the notebook

Open `final_copy_of_Biointerphase_D_Datasets.ipynb` in [Google Colab](https://colab.research.google.com/). Upload the notebook if it is not already available in the repository.

### 3. Install dependencies

Run the following in a Colab code cell if these packages are not already installed:

```python
%pip install numpy pandas matplotlib scikit-learn lightgbm shap joblib
```

### 4. Configure data access

Create a folder in Google Drive and update `DATA_DIR` in the notebook's `SETUP` cell to match your folder. For example:

```python
DATA_DIR = "/content/drive/MyDrive/BiointerphaseD/"
```

Run the setup cell and authorize Google Drive access. The notebook checks for existing CSV files and attempts to download missing files from the project's repository. If a download fails, obtain the corresponding CSV from the repository's `data/` directory and place it in your configured folder. Large data files may require Git LFS access.

### 5. Run the notebook

Run cells in order, from top to bottom:

| Section | Purpose |
| --- | --- |
| SETUP | Configure data folder and load files |
| TASK 1–8 | Data inventory, cleaning, labeling, merging, and EDA |
| MODEL 1–8 | Validation, feature engineering, baselines, LightGBM, and evaluation |
| MODEL 9–11 | Ordinal early warning, 14-day outlook, and SHAP explanations |
| MODEL 12–15 | Bloom onset, wind analysis, regional training, and final onset model |
| MODEL 17–19 | Refinement and recalibration, risk summary, and rebuilt early-warning model |

The notebook writes processed data and model outputs under `DATA_DIR/data/processed/`, including:

- `features_daily.csv` — daily forecasting features
- `eda_master_daily.csv` — exploratory analysis table
- `models/test_results.csv` — initial model test results
- `models/onset_final_results.csv` — final onset evaluation
- `models/early_warning_rebuilt_comparison.csv` — early-warning evaluation
- `models/onset_final_h7.joblib` and `models/onset_final_h14.joblib` — fitted onset models

To generate an example risk summary, run MODEL 18 after its prerequisite cells. Change the summary date to explore other dates supported by the available data.

---

## 🏗️ **Project Overview**

This project was developed as part of the Break Through Tech AI Studio program in collaboration with Biointerphase, a company focused on monitoring, predicting, and reducing biological risks in water.

Harmful algal blooms, commonly known as red tide in our study context, occur when algae such as *Karenia brevis* reach elevated concentrations. These blooms can harm marine life, affect human health, and disrupt tourism and coastal economies.

Our goal was to forecast bloom risk 7 and 14 days in advance in Sarasota Bay and nearby Gulf waters, extending from Anna Maria Island to Venice (26.9–27.6°N, 82.3–82.9°W). Rather than only predicting whether a bloom would continue, we also focused on identifying when a new bloom might begin and when algae counts might reach an elevated-risk threshold.

Earlier warnings could help environmental researchers and monitoring teams prioritize sampling, prepare mitigation resources, and make more informed decisions before a bloom develops.

---

## 📊 **Data Exploration**

### Data Sources

We explored seven publicly available environmental datasets, stored as eight CSV files because chlorophyll-a uses two satellite products. The following approximate coverage and sizes are from our presentation.

| Dataset | Description | Coverage / Size |
| --- | --- | --- |
| NOAA HABSOS | *K. brevis* cell counts; basis of the target labels | 1953–2026; ~219,000 samples |
| Satellite chlorophyll-a | Satellite-derived indicator of algae abundance | 2010–2026; ~11 million pixels |
| Florida nutrients | Nitrogen and phosphorus measurements | 2006–2025; ~514,000 rows |
| Bradenton weather | Air temperature and precipitation | 2015–2025; daily |
| Sarasota wind | Wind speed, direction, and weather | 2022–2026; hourly |
| Mote Marine bottom temperature | Water temperature | 2020–2025; hourly |
| Florida cyanotoxins | Toxin concentrations; explored but excluded from modeling | 2015–2025; ~99,000 rows |

### Target Variable

We used the daily maximum observed *K. brevis* cell concentration within the study area to assign three bloom levels:

| Risk Level | Cell Concentration (cells/L) | Sampled Days | Share |
| --- | --- | ---: | ---: |
| No bloom | Below 1,000 | 4,753 | 62.1% |
| At risk | 1,000–10,000 | 922 | 12.1% |
| Bloom | Above 10,000 | 1,973 | 25.8% |

These counts describe the full study-area labeled history, not just the modeling period. Missing cell counts were excluded rather than classified as no bloom. The at-risk class was the smallest, making it particularly challenging to predict.

### Data Cleaning and Preparation

Real-world environmental data presented challenges such as inconsistent formats, missing observations, different units, and unequal time coverage. We addressed these by:

- Standardizing dates, coordinates, station identifiers, and measurement units.
- Filtering observations to the study region and aligning sources on a daily calendar.
- Converting wind directions into east-west and north-south components to avoid incorrect arithmetic averages of circular angles.
- Combining two chlorophyll-a products, rescaling the older product and retaining missing values rather than artificially filling cloudy observations.
- Excluding cyanotoxin data because very few observations reached risky concentrations.

### Key EDA Findings

- **Seasonality:** Approximately 40% of sampled days in September–November had a bloom, compared with 13% in April.
- **Chlorophyll-a:** Had the strongest same-day environmental correlation with bloom level (Spearman correlation approximately 0.21).
- **Weak individual relationships:** No individual environmental variable showed a strong correlation, motivating a model that combines multiple signals.
- **Wind:** The relationship between easterly winds and blooms weakened by approximately 40% after accounting for seasonality but remained detectable. Adding wind did not improve the final forecast sufficiently to retain it.

---

## 🧠 **Model Development**

### Feature Engineering

We developed 64 features for the initial bloom-level models, organized into six categories:

| Feature Family | Examples |
| --- | --- |
| Rolling averages | 7- and 30-day averages of environmental measurements |
| Bloom history | Last observed bloom level, cell counts, recent bloom frequency |
| Neighboring waters | Historical algae activity south, offshore, and north of Sarasota |
| Seasonality | Cyclical day-of-year encoding |
| Chlorophyll anomaly | Chlorophyll relative to typical monthly conditions |
| Water conditions | Water temperature and salinity recorded with HABSOS samples |

Features were designed using information available by the forecast issue date. The notebook includes a reporting-delay option, although its default assumes immediate availability of HABSOS observations.

### Baselines and Initial Models

We compared persistence (last observed bloom level available at forecast time), logistic regression, decision trees, and LightGBM. The three-class models predicted no bloom, at risk, or bloom at 7- and 14-day horizons.

LightGBM hyperparameters and class decision weights were evaluated using time-ordered cross-validation. SHAP was used to interpret the final 7-day LightGBM model.

### Training and Evaluation

The initial models used chronological rather than random splitting to reflect real forecasting:

| Horizon | Training Rows | Held-out Test Rows |
| --- | ---: | ---: |
| 7 days | 2,738 | 687 |
| 14 days | 2,732 | 687 |

Training covered 2010 to early 2021, with held-out testing beginning February 5, 2021. A horizon-specific gap separated training and test dates. Evaluation included macro-F1, precision, recall, ROC-AUC, average precision, and Brier skill for relevant probabilistic models. Later onset and early-warning experiments also used time-ordered whole-record cross-validation; those results are identified separately below.

### Final Bloom Onset Model

Because blooms often persist for weeks, predicting whether a new bloom will begin provides more useful early-warning information than predicting the continuation of an existing bloom.

Our final onset model uses logistic regression to estimate the probability that a bloom starts within the next 7 or 14 days when no bloom has recently been observed. It incorporates longer algae-history windows of up to 60 days and was trained using four west Florida regions: Sarasota, Tampa Bay, Charlotte Harbor, and Fort Myers–Naples. Performance was evaluated on Sarasota.

Probabilities were calibrated using out-of-fold predictions and subsequently adjusted using recent historical onset rates. Feature trimming and a logistic regression–LightGBM ensemble were tested but were not retained because they did not meet the project's improvement criterion at both horizons.

### Early-Warning Model

We also investigated whether algae counts would reach at least 1,000 cells/L. The original ordinal LightGBM approach used two binary thresholds. The rebuilt early-warning model uses logistic regression, multi-region training, and longer surrounding-water history to improve detection of elevated risk.

---

## 📈 **Results & Key Findings**

### Initial Three-Class Model

Held-out Sarasota test results for the initial models:

| Metric | 7-Day LightGBM | 14-Day LightGBM |
| --- | ---: | ---: |
| Accuracy | 83% | 81% |
| Macro-F1 | 0.580 | 0.537 |
| Bloom recall | 75.8% | 70.2% |
| At-risk recall | 10.0% | 5.0% |
| ROC-AUC (one-vs-rest) | 0.841 | 0.750 |
| Persistence macro-F1 | 0.590 | 0.613 |

Although LightGBM detected many bloom days, it struggled with the rare at-risk category and did not outperform persistence on macro-F1 at either horizon. This motivated the shift toward onset prediction and early warning.

### Final Bloom Onset Results

Time-ordered whole-record cross-validation, scored on Sarasota:

| Metric | 7-Day Forecast | 14-Day Forecast |
| --- | ---: | ---: |
| ROC-AUC | 0.779 | 0.750 |
| Average precision | 0.314 | 0.330 |
| Seasonal baseline average precision | 0.078 | 0.145 |
| Bloom onsets warned | 6 of 8 | 5 of 8 |

A warning was defined as a day in the highest-risk 20% of scored days; the event check looked for warnings 1–14 days before onset. The 7-day model achieved approximately four times the seasonal baseline's average precision. The small number of evaluated onset events means these results are encouraging but not conclusive.

### Rebuilt Early-Warning Results

| Evaluation | Horizon | Original LightGBM ROC-AUC | Rebuilt Logistic Regression ROC-AUC |
| --- | --- | ---: | ---: |
| Whole-record CV | 7 days | 0.854 | 0.900 |
| Whole-record CV | 14 days | 0.823 | 0.877 |
| Held-out test | 7 days | 0.926 | 0.932 |
| Held-out test | 14 days | 0.891 | 0.919 |

The rebuilt model improved risk ranking at both horizons. The cross-validation gains passed the notebook's month-block resampling improvement criterion. Alert-level performance still varied by horizon and evaluation period.

### Main Findings

- Recent algae detections and bloom history were important predictors.
- Algae activity in surrounding waters over the previous 30–60 days was particularly useful for onset prediction.
- A simpler logistic regression model performed better than the earlier onset approaches tested.
- Model performance should be interpreted alongside class imbalance, data coverage, and the small number of onset events. Formal demographic fairness evaluation was not part of this environmental forecasting project.

### Automated Bloom-Risk Summary

We developed a reporting prototype that converts model predictions into a concise summary for monitoring teams. Example notebook output for Sarasota on September 5, 2026:

| Component | Example Output |
| --- | --- |
| Risk level | Low |
| 7-day onset probability | 3% (seasonal average: 17%) |
| 14-day onset probability | 5% (seasonal average: 32%) |
| Trend | Steady compared with seven days earlier |
| Main drivers | No recent detected algae in surrounding waters; seasonal signals |
| Data freshness | HABSOS: 121 days old; satellite chlorophyll: current |

This prototype helps users understand what drives a forecast and whether its inputs are recent enough to support decisions. Missing or stale data remain important limitations: in this example, 14 of 26 model inputs were missing. A low predicted probability should not be treated as proof that algae are absent.

The summary supports Biointerphase's goal of preparing mitigation resources and monitoring relevant waters before blooms occur. It is a research prototype, not a validated operational warning system.
---

## 🚀 **Next Steps**

- Explore additional environmental datasets and validate models across more coastal regions and bloom onset events.
- Test realistic reporting delays and evaluate robustness to missing data.
- Recalibrate probabilities regularly as new observations become available.
- Work with Biointerphase scientists to select risk thresholds and alert criteria based on operational needs.
- Develop a forecasting and reporting agent that automatically retrieves current data, runs models, and distributes weekly risk summaries to monitoring teams.

---

## 📝 **License**

No specific open-source license has been assumed.

---

## 📄 **References** (Optional but encouraged)


- [Project repository and source datasets](https://github.com/Break-Through-Tech/Biointerphase-1D-forecasting-harmful-algal-bloom-risk)
- [NOAA National Centers for Environmental Information](https://www.ncei.noaa.gov/) — Harmful Algal BloomS Observing System (HABSOS) and environmental data.
- [Florida Fish and Wildlife Conservation Commission](https://myfwc.com/) — red tide monitoring and cell count data.
- [Mote Marine Laboratory](https://mote.org/) — marine environmental observations.
- [Break Through Tech](https://www.breakthroughtech.org/) — AI Studio program.
- [Download Presentation (PPTX)](./presentation.pptx)

- Project materials: `Biointerphase_D_project.ipynb` and `BioInterphaseD Final Presentation - BTT.pptx`.
- [Download Presentation (PPTX)](./BioInterphase-Final-Presentation-BTT.pptx)
---

## 🙏 **Acknowledgements** (Optional but encouraged)

We thank Mia Maksin, our project sponsor at Biointerphase, for her guidance and feedback throughout the project, and Eric Bayless, our AI Studio coach, for his support.

We also thank Break Through Tech AI Studio for the opportunity to apply machine learning to a real-world environmental challenge. 
