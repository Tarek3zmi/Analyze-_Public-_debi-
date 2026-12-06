# 📊 Public Service Appointments: Attendance, No-Show Analytics & Live Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68%20Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Records-419%2C990%20Cleaned%20Rows-10B981)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Streamlit%20App-2563EB?logo=streamlit&logoColor=white)](https://final-project-depi-r5.streamlit.app/)

> **DEPI Final Graduation Project** — An end-to-end Data Analytics, Machine Learning, and Interactive Decision-Support solution analyzing **419,990 public service appointments (2023–2024)** across **4 branches** and **8 service types** to diagnose unfulfilled slots, quantify key No-Show drivers, and predict appointment risk in real time.

---

## 🎯 1. Business Problem & Executive Summary

Nearly **1 in 4 booked public service appointments (23.07% / 96,884 slots)** goes unfulfilled — either ending in a **No-Show (15.30% / 64,254)** or a **Cancellation (7.77% / 32,630)**. Because No-Shows are nearly **2x larger** than cancellations and give offices zero advance notice to reallocate staff, reducing No-Shows is the #1 operational lever for recovering wasted public service capacity.

### Overall KPI Snapshot (`N = 419,990` Cleaned Appointments)

| Metric | Rate (% of All) | Volume |
|---|---:|---:|
| **Attended** | **72.19%** | 303,207 |
| **No-Show** | **15.30%** | 64,254 |
| **Cancelled** | **7.77%** | 32,630 *(79.46% Client / 20.54% Office)* |
| **Combined Unfulfilled (No-Show + Cancelled)** | **23.07%** | 96,884 |
| **Rescheduled** | 3.63% | 15,254 |
| **Unknown** | 1.11% | 4,645 |

*Unified Metric Convention:* All EDA rates use **all cleaned appointments (`N = 419,990`)** as a single consistent denominator across all sections for apples-to-apples comparisons.

---

## 📁 2. Project Structure

```text
depi_final_project/
├── final_project.ipynb          # Complete end-to-end notebook (210 cells, 0 errors)
│   ├── Section 1                # Data Understanding & Data Quality Audit
│   ├── Section 2                # Data Cleaning, Validation & Feature Engineering
│   ├── Section 3 (3.1 – 3.4)    # Full EDA (Operations, Time, Behavior & Executive Report)
│   └── Section 4 (4.1 – 4.7)    # Basic Machine Learning (No-Show Prediction & Risk Tiers)
├── app.py                       # 7-Slide Interactive Streamlit Presentation & Live ML App
├── .streamlit/
│   └── config.toml              # Dual Light/Dark BI Theme (Inter font & custom palettes)
├── data/
│   ├── public_service_appointments.csv   # Raw dataset (423,360 rows × 12 columns)
│   └── cleaned_appointments.csv          # Cleaned dataset (419,990 rows × 26 columns)
├── requirements.txt             # Python dependencies for Streamlit & ML
└── README.md                    # Project documentation
```

---

## 🔄 3. End-to-End Methodology

### Phase 1: Data Understanding (`423,360` Raw Rows × `12` Columns)
- Audited data types, duplicates, missingness patterns, category casing/whitespace, date ranges, and cross-column logical consistency.
- Uncovered `2031-05-01` placeholder dates, negative `lead_time_days`, `day_of_week` mismatches, `397` cancelled rows with missing `attendance_outcome`, and exact duplicate records.

### Phase 2: Data Cleaning & Feature Engineering (`419,990` Clean Rows × `26` Columns)
- Recovered valid dates from placeholder anomalies, recalculated `lead_time_days` and `day_of_week`, enforced logical consistency between `cancellation_status` and `attendance_outcome`, removed exact duplicates, and standardized all text categories.
- Engineered **14 analytical features**: calendar fields (`scheduled_year`, `scheduled_month`, `scheduled_month_name`, `scheduled_quarter`, `is_weekend` for Fri–Sat), intraday windows (`scheduled_hour`, `time_period`), `lead_time_bucket`, client history (`client_total_bookings`, `is_repeat_client`), and binary KPI flags (`reminder_sent_flag`, `is_cancelled`, `is_no_show`, `is_attended`).

### Phase 3: Exploratory Data Analysis (`Sections 3.1 – 3.4`)
- **3.1 Operations, Branches & Services:** Overall KPIs, cancellation source breakdown, branch volume vs. rates, service type volume vs. risk, and Branch × Service heatmap.
- **3.2 Time Trends & Intraday Patterns:** 2023 vs. 2024 monthly/quarterly stability, day-of-week patterns, weekend vs. weekday test, hourly U-shaped curve, and Day × Time Period heatmap.
- **3.3 No-Show Drivers & Client Behavior:** Reminder effectiveness, lead-time impact on No-Shows & cancellations, Reminder × Lead Time interaction, and first-time vs. repeat client analysis.
- **3.4 Executive Summary & Recommendations:** Consolidated English & Arabic executive reports with prioritized operational actions.

### Phase 4: Machine Learning — Appointment No-Show Prediction (`Sections 4.1 – 4.7`)
- **Problem Formulation:** Binary Classification on active completed outcomes (`Attended` vs. `No-Show`, `367,461` rows; **17.49% No-Show**).
- **Leakage-Free Pipeline:** Stratified 3-way split (`64% Train / 16% Validation / 20% Test`) **before** median imputation, one-hot encoding, and `StandardScaler` fitting (strictly on `X_train`). Excluded all post-appointment columns and redundant collinear buckets.
- **Imbalance Handling:** Demonstrated why unbalanced models get misleading accuracy (~82.5%) with ~0% Recall, then applied `class_weight='balanced'` across fast, interpretable models (**Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gaussian Naive Bayes**).
- **Evaluation & Business Output:** Selected the top model via Validation `ROC-AUC`, evaluated once on the held-out Test set (`ROC-AUC ≈ 0.63–0.64`, `Recall ≈ 58%–60%`), confirmed top predictors via Random Forest **Feature Importance**, and translated predicted probabilities into **Low / Medium / High Risk Tiers**.

---

## 💡 4. Key Analytical Findings

### What Actually Drives No-Shows vs. What Does Not

| Category | Factor | Verified Evidence |
|---|---|---|
| **🔥 Strong Drivers** | **Service Type** | **3.04x spread:** `Tax Consultation` (**24.80%**) & `Social Insurance` (**19.46%**) vs. `Property Registration` (**8.15%**). Top 3 services generate **61%** of all No-Shows. |
| | **Booking Lead Time** | No-Show rises **+8.0 pp** from `Short (1–7d)` (**13.05%**) to `Very Long (31–90d)` (**21.04%**); combined No-Show + Cancel reaches **32.15%**. |
| | **Reminder Coverage** | Reminders reduce No-Show by **−4.16 pp** (**17.88% → 13.72%**, ~23% relative drop) across every lead-time tier, yet **37.99%** receive no reminder. |
| | **Edge Hours (08:00 & 16:00)** | Sharp U-shaped curve: midday stays flat (**14.3%–14.7%**), while **08:00 (18.73%)** and **16:00 (18.26%)** generate **24.2%** of all No-Shows from just **20%** of slots. |
| | **Monday Outlier** | **Monday (17.77%)** is +2.5 pp above all other days (**14.69%–15.10%**), peaking at **Monday 08:00 (21.66%)** and **Monday 16:00 (20.52%)**. |
| **✅ Non-Drivers** | **Branch Location** | Virtually flat across all 4 offices (**15.14%–15.37%**) despite `Central Office` handling **34.97%** of volume. |
| | **Seasonality (Month/Quarter)** | Completely stable year-round across 2023–2024 (**14.91%–16.02%**). |
| | **Weekend (Fri–Sat)** | **14.94%** — identical to non-Monday weekdays (**14.86%**). |
| | **Repeat vs. First-Time Client** | **15.29%** vs. **15.36%** — booking frequency does not reduce No-Show risk. |

---

## 🚀 5. Prioritized Business Recommendations

| Priority | Target Lever | Recommended Action | Expected Impact |
|---|---|---|---|
| **P1 — Quick Win** | **Universal Reminders** *(37.99% uncovered)* | Expand automated SMS/WhatsApp reminders to 100% of bookings, plus two-stage reminders (7d + 24h) for bookings >14 days. | ~4 pp No-Show reduction on uncovered bookings (~6,500+ recovered slots). |
| **P2 — Service-First** | **High-Risk Services** *(`Tax`, `Social Insurance`, `Driving License`)* | Roll out 24-hour confirmation prompts across **all 4 branches**, piloting in **Central Office** (35% of volume). | Directly targets **61%** of total No-Show volume. |
| **P3 — Time-Targeted** | **Monday & Edge Hours** *(08:00 & 16:00)* | Deploy morning-before alerts and a controlled **3%–5% overbooking buffer** strictly on Monday opening/closing hours. | Addresses **24.2%** of all No-Shows while touching only **20%** of daily slots. |
| **P4 — Queue Control** | **Long Lead-Time Bookings** *(>30 days)* | Introduce rolling booking windows or waitlist backfill so queues stay under 30 days. | Cuts the **32.15%** combined No-Show + Cancellation loss. |
| **P5 — Self-Service** | **Client Cancellations** *(79.46% of cancels)* | Provide one-click digital cancel/rebook links to convert silent No-Shows into early reallocatable slots. | Recovers capacity without adding call-center load. |

---

## 🖥️ 6. Interactive Streamlit Presentation & Live ML App (`app.py`)

Built with **Streamlit 1.68** and **Apache ECharts 6.1** (smooth animations, dual Light/Dark BI theme, Material icons, and real-time pill filters):

1. **Overview:** Sparkline KPI cards, attendance distribution, cancellation donut, and an **Animated Sankey Flow Diagram** (`Branch → Service → Outcome`).
2. **Branches & Services:** Dual-axis branch chart, **click-to-drilldown** service risk bars, and interactive `Service × Branch` heatmap.
3. **Time & Intraday:** Zoomable monthly stability chart, Monday outlier bar chart, hourly U-curve, and `Day × Time Period` heatmap.
4. **Drivers & Clients:** Reminder effectiveness, lead-time escalation, `Reminder × Lead Time` interaction, and repeat-client comparison.
5. **Impact Scorecard:** Visual spread comparison separating true drivers from non-drivers.
6. **Action Simulator:** Prioritized P1–P5 roadmap + **Interactive What-If Simulator** with an animated ECharts gauge.
7. **Live Risk Checker:** Real calibrated ML model scoring any custom appointment live into **Low / Medium / High Risk** with automated staff recommendations.

### 🌐 Live Demo

👉 **[Launch the Interactive Presentation & Live ML Risk Checker](https://final-project-depi-r5.streamlit.app/)**

### How to Run Locally

```powershell
# 1. Clone the repository
git clone https://github.com/Tarek3zmi/Analyze-_Public-_debi-.git
cd Analyze-_Public-_debi-

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the interactive presentation
python -m streamlit run app.py
```

---

## 📖 7. Key Data Dictionary

| Column | Description |
|---|---|
| `appointment_id` / `client_pseudo_id` | Unique appointment identifier and anonymized citizen ID |
| `appointment_type` | One of 8 public service categories (e.g., `Tax Consultation`, `ID Card Renewal`) |
| `branch` | Service office location (`Central`, `North`, `East`, `South Office`) |
| `scheduled_date` / `booking_date` | Appointment date and original booking date (2023–2024) |
| `lead_time_days` / `lead_time_bucket` | Days between booking and appointment (`Same-day` to `Very Long 31-90`) |
| `scheduled_hour` / `time_period` | Opening (`08:00`), Morning Peak, Lunch Dip, Afternoon, Closing (`16:00`) |
| `day_of_week` / `is_weekend` | Day name and weekend indicator (`1` = Friday/Saturday) |
| `reminder_sent` / `reminder_sent_flag` | Whether an appointment reminder was sent (`Yes`/`No`, `1`/`0`) |
| `cancellation_status` | `Not Cancelled`, `Cancelled by Client`, or `Cancelled by Office` |
| `attendance_outcome` | Final status (`Attended`, `No-Show`, `Cancelled`, `Rescheduled`, `Unknown`) |
| `is_attended` / `is_no_show` / `is_cancelled` | Binary KPI indicator flags (`1`/`0`) used across EDA & ML |

---

## 👥 8. Team & Program

- **Program:** Digital Egypt Pioneers Initiative (**DEPI**) — Data Analytics Track
- **Team Members:**
  - **Eng. Sama:** Data Cleaning — Dates, Lead Time & Consistency (`Section 2.1`) and Operations, Branches & Service Types EDA (`Section 3.1`)
  - **Eng. Hager:** Data Cleaning — Deduplication, Standardization & Missing Values (`Section 2.2`), Time Trends & Intraday Patterns EDA (`Section 3.2`), and Machine Learning (`Section 4`)
  - **Eng. Tarek Mohamed Azmy:** Data Understanding (`Section 1`), Feature Engineering & Export (`Section 2.3`), No-Show Drivers & Client Behavior EDA (`Section 3.3`), Executive Report (`Section 3.4`), Machine Learning Integration (`Section 4`), and Interactive Streamlit App (`app.py`)
