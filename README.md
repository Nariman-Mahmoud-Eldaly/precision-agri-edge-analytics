# Santander Product Cross-Sell Prediction (Out-of-Time Baseline)

An end-to-end machine learning pipeline built with Scikit-Learn and Pandas to predict whether an existing bank customer will purchase a new financial product (specifically, a Credit Card `ind_tjcr_fin_ult1`) in the subsequent month ($M+1$).

---

##  Project Overview & Problem Framing

* **Business Question:** Which active bank customers are most likely to subscribe to a new product next month, allowing targeted telemarketing and campaign management?
* **Population:** Existing bank customers who do **NOT** currently hold the target product during month $M$.
* **Observation Window:** Snapshot data from January 2016 through April 2016.
* **Target Definition ($M \rightarrow M+1$):**
  * `target = 1`: Customer did not own the product in month $M$, but acquired it in month $M+1$.
  * `target = 0`: Customer did not own the product in month $M$, and still does not own it in month $M+1$.
  * *Note:* Rows where the customer already owned the product in month $M$ are dropped, as existing product holders cannot be cross-sold the same product.

---

##  Data Pipeline & Architecture

### 1. Memory-Aware Streaming & Sampling
* Streaming `train_ver2.csv` via `chunksize=200000` to handle memory constraints.
* Subsampling 100,000 unique customer IDs (`ncodpers`) and filtering for continuous snapshot dates (`2016-01` to `2016-05`).

### 2. Leakage Prevention & Out-of-Time Splitting
* **Temporal Split:** Data is split chronologically to mirror real-world model deployment rather than a random shuffle split.
  * **Train Set:** Monthly snapshots up to `2016-02-28`.
  * **Gap Month:** `2016-03-28` (left unobserved to prevent feature spillover).
  * **Test Set:** Monthly snapshot `2016-04-28`.
* **Feature Leakage Prevention:** Future ownership flags (`product_next_month`) are strictly isolated to target construction and deleted prior to model feature construction.

### 3. Feature Preprocessing
* **Numerical Imputation:** Missing values in demographic columns (`age`, `antiguedad`, `renta`) are imputed using the **training set median**.
* **Categorical Encoding:** Nominal attributes (`sexo`, `segmento`, `ind_empleado`, `pais_residencia`) are encoded via `OneHotEncoder(handle_unknown='ignore')` fitted exclusively on the training set.

---

##  Model Architecture & Implementation

A controlled `DecisionTreeClassifier` is deployed to maintain interpretability and control overfitting:

```python
tree_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=100,
    class_weight='balanced',
    random_state=42
)
