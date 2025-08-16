# 🌍 Global Life Expectancy Prediction

This project demonstrates an end-to-end machine learning workflow to predict the life expectancy of a country based on a wide range of socio-economic, health, and demographic indicators from the World Bank. The project covers advanced data acquisition from a live API, robust data cleaning and imputation, exploratory data analysis, model training, and deployment as an interactive web application.

---

## 📥 Data Collection

The data was sourced directly from the World Bank's World Development Indicators (WDI) database via its public API.

The process involved several challenges due to the large scope of the request (39 indicators across 51 years for all countries). Initial attempts using the `wbdata` library and batch requests failed due to API limitations and outdated library versions.

The final, successful approach involved building a custom script using the `requests` library to fetch the data one indicator at a time. This robust method bypassed the API's complexity limits and successfully assembled a comprehensive dataset.

---

### Key Features in the Dataset

The final dataset contains 35 powerful features spanning several categories:

- **Economic Indicators:** GDP per capita, GNI per capita, GINI index, Poverty headcount ratio, Unemployment rate.
- **Health & Mortality:** Mortality rate (under-5, infant, neonatal), Current health expenditure, Hospital beds, HIV incidence, Tuberculosis detection rate.
- **Lifestyle & Environment:** Alcohol consumption, Smoking prevalence (male & female), Prevalence of obesity, PM2.5 air pollution.
- **Education:** School enrollment (primary, secondary), Literacy rate, Mean years of schooling.
- **Demographics:** Population growth, Urban/Rural population, Birth rate, Death rate.

---

## 🧹 Data Cleaning

The raw dataset contained a massive number of missing values, as many indicators were not tracked consistently across all countries, especially in earlier decades. Simply dropping rows with missing data was not an option as it would have eliminated most of the dataset.

A smart time-series imputation strategy was implemented:

1. The data was sorted by Country and Year.
2. For each country, missing values were filled using a forward-fill (`ffill`) followed by a backward-fill (`bfill`). This uses the last or next known value for that specific country, preserving the time-series nature of the data.
3. Any remaining missing values (for countries that never reported a specific indicator) were filled with the global median for that feature.

This multi-step process resulted in a clean, complete dataset with no missing values, ready for analysis.

---

## 📈 Exploratory Data Analysis (EDA)

EDA was performed to uncover key trends and relationships in the cleaned data.

### Correlation Heatmap

![Correlation Heatmap](images/01_correlation_heatmap.png)

**Analysis:** The heatmap immediately revealed strong relationships. Life expectancy shows a very strong negative correlation (-0.92) with the under-5 mortality rate, confirming that lower child mortality is linked to longer lifespans. It also has a strong positive correlation (+0.80) with school enrollment, highlighting the powerful connection between education and health outcomes.

### Global Trend Over Time

![Global Life Expectancy Trend](images/02_global_life_expectancy_trend.png)

**Analysis:** This plot shows a clear and steady increase in the global average life expectancy from ~60 years in 1973 to over 72 years in the 2020s. A notable dip is visible around 2020, which is likely attributable to the global impact of the COVID-19 pandemic.

### GDP vs. Life Expectancy

![GDP vs Life Expectancy](images/03_gdp_vs_life_expectancy.png)

**Analysis:** This scatter plot confirms the strong positive relationship between a country's wealth and its population's health. As GDP per capita increases, life expectancy also increases. The relationship is logarithmic, with the most significant gains in life expectancy occurring as countries move out of poverty.

---

## 🤖 Model Training

### Preprocessing

Before training, two final steps were taken:

- **Feature Selection:** The non-numeric Country column was dropped. All other 30+ numerical columns, including Year, were used as features (`X`) to predict Life expectancy (`y`).
- **Feature Scaling:** A `StandardScaler` was fitted to the training data to normalize all features to a common scale. This is crucial for regularization models like ElasticNet and ensures that features with larger scales (like GDP) do not unfairly dominate the model.

### Model Performance

Two linear models were trained and evaluated on an unseen test set.

| Model             | R-squared (R²) | Mean Absolute Error (MAE) |
|-------------------|:--------------:|:-------------------------:|
| Linear Regression |     0.9999     |        0.07 years         |
| ElasticNet        |     0.9962     |        0.43 years         |

**Conclusion:** The Linear Regression model was selected as the final model. It achieved a near-perfect R-squared score and an incredibly low MAE, indicating its predictions are, on average, off by only 0.07 years (about 25 days).

- The final model's predictions are very close to the actual values.  
  ![Actual vs Predicted](images/04_actual_vs_predicted.png)
- Feature importance analysis shows which indicators most strongly influence life expectancy.  
  ![Feature Importance](images/05_feature_importance.png)

---

## 🚀 Web Application

A user-friendly web application was built using Streamlit to serve the trained model.

**Features:**

- Interactive sliders and inputs for key socio-economic and health indicators.
- Real-time life expectancy prediction.
- A clean, multi-column layout for an intuitive user experience.

---

## ⚙️ How to Run the Project Locally

**Clone the Repository:**
```bash
git clone <repository-url>
cd <repository-directory>
```

## 📁 Project Structure

```
Day6/
├── app.py                        # Streamlit web application for life expectancy prediction
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── features.pkl                  # Pickled feature list for model input
├── life_expectancy_model.pkl     # Trained machine learning model (pickle file)
├── scaler.pkl                    # Scaler object for feature normalization
├── training_means.pkl            # Mean values used for imputation or scaling
├── data/
│   ├── life_expectancy_cleaned.csv      # Cleaned and imputed dataset ready for modeling
│   └── raw_data/
│       └── life_expectancy_1973-2024.csv   # Raw data collected from the World Bank API
├── images/
│   ├── 01_correlation_heatmap.png           # Correlation heatmap from EDA
│   ├── 02_global_life_expectancy_trend.png  # Global life expectancy trend over time
│   ├── 03_gdp_vs_life_expectancy.png        # GDP vs. life expectancy scatter plot
│   ├── 04_actual_vs_predicted.png           # Actual vs. predicted values plot
│   └── 05_feature_importance.png            # Feature importance visualization
├── notebooks/
│   ├── collecting_data.ipynb         # Notebook for data collection from API
│   ├── data_cleaning.ipynb           # Notebook for data cleaning and imputation
│   ├── EDA.ipynb                     # Exploratory Data Analysis notebook
│   └── model_training.ipynb          # Model training and evaluation notebook

- Each file and folder is designed for a specific stage: data collection, cleaning, analysis, modeling,
```
**Install Dependencies:**  
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

**Run the Streamlit App:**
```bash
streamlit run app.py
```

Open your web browser and navigate to the local URL provided by Streamlit (usually [http://localhost:8501](http://localhost:8501)).