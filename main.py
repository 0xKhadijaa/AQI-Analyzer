import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, f1_score, precision_score, recall_score)
import joblib
import warnings
warnings.filterwarnings('ignore')

# AQI CALCULATION

def calculate_aqi_sub_index(conc, breakpoints):
    for (low_conc, high_conc, low_aqi, high_aqi) in breakpoints:
        if low_conc <= conc <= high_conc:
            return ((high_aqi - low_aqi) / (high_conc - low_conc)) * (conc - low_conc) + low_aqi
    return 500.0 

# US EPA METHOD -> MAX OF SUB-INDICES

def calculate_aqi(pm25, pm10, no2, so2, co, o3):
    
    # PM2.5
    pm25_breakpoints = [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 500.4, 301, 500)
    ]
    
    # PM10
    pm10_breakpoints = [
        (0, 54, 0, 50),
        (55, 154, 51, 100),
        (155, 254, 101, 150),
        (255, 354, 151, 200),
        (355, 424, 201, 300),
        (425, 604, 301, 500)
    ]
    
    # NO2
    no2_breakpoints = [
        (0, 53, 0, 50),
        (54, 100, 51, 100),
        (101, 360, 101, 150),
        (361, 649, 151, 200),
        (650, 1249, 201, 300),
        (1250, 2049, 301, 500)
    ]
    
    # SO2
    so2_breakpoints = [
        (0, 40, 0, 50),
        (41, 80, 51, 100),
        (81, 380, 101, 150),
        (381, 800, 151, 200),
        (801, 1600, 201, 300),
        (1601, 2000, 301, 500)
    ]
    
    # CO
    co_breakpoints = [
        (0.0, 4.4, 0, 50),
        (4.5, 9.4, 51, 100),
        (9.5, 12.4, 101, 150),
        (12.5, 15.4, 151, 200),
        (15.5, 30.4, 201, 300),
        (30.5, 50.4, 301, 500)
    ]
    
    # O3
    o3_breakpoints = [
        (0, 50, 0, 50),
        (51, 100, 51, 100),
        (101, 168, 101, 150),
        (169, 208, 151, 200),
        (209, 748, 201, 300),
        (749, 1000, 301, 500)
    ]
    
    i_pm25 = calculate_aqi_sub_index(pm25, pm25_breakpoints)
    i_pm10 = calculate_aqi_sub_index(pm10, pm10_breakpoints)
    i_no2  = calculate_aqi_sub_index(no2, no2_breakpoints)
    i_so2  = calculate_aqi_sub_index(so2, so2_breakpoints)
    i_co   = calculate_aqi_sub_index(co, co_breakpoints)
    i_o3   = calculate_aqi_sub_index(o3, o3_breakpoints)
    
    return max(i_pm25, i_pm10, i_no2, i_so2, i_co, i_o3)

def aqi_to_category(aqi):
    if aqi <= 100:
        return 'Good'
    elif aqi <= 150:
        return 'Slightly Unhealthy'
    elif aqi <= 300:
        return 'Unhealthy'         
    else:
        return 'Hazardous'

# Data Reading

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(" Data loaded successfully.")
    return df


# Remove Invalid dates and Convert the datatype

def convert_and_validate_dates(df: pd.DataFrame) -> pd.DataFrame:
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    invalid_dates = df['Date'].isnull().sum()
    print(f"Date conversion done. Invalid/missing dates: {invalid_dates}")
    return df

# Data Cleaning

def validate_data_ranges(df: pd.DataFrame) -> None:
    pollutants = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
    print("\nValidity Checks:")
    print("Invalid pollutant values (negative):")
    print((df[pollutants] < 0).sum())
    print(f"Invalid temperature values: {((df['Temperature'] < -50) | (df['Temperature'] > 60)).sum()}")
    print(f"Invalid humidity values: {((df['Humidity'] < 0) | (df['Humidity'] > 100)).sum()}")
    print(f"Invalid wind speed values: {(df['Wind Speed'] < 0).sum()}")


# IQR Capping for Outliers

def handle_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        original = df[col].copy()
        df[col] = np.clip(df[col], lower, upper)
        clipped = (df[col] != original).sum()
        print(f"{col}: {clipped} values clipped.")
    return df

# Rmove duplicates

def deduplicate_and_check_nulls(df: pd.DataFrame) -> pd.DataFrame:
    print(f"Rows before deduplication: {df.shape[0]}")
    df.drop_duplicates(inplace=True)
    print(f"Rows after deduplication: {df.shape[0]}")
    print("Final null check:")
    print(df.isnull().sum())
    return df

# Country wise Median Imputation for Missing Values

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    print("\n Handling missing values...")
    
    num_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'Temperature', 'Humidity', 'Wind Speed']
    
    print("Missing values before imputation:")
    print(df[num_cols].isnull().sum())
    
    for col in num_cols:
        df[col] = df.groupby('Country')[col].transform(lambda x: x.fillna(x.median()))
    
    for col in num_cols:
        if df[col].isnull().any():
            global_median = df[col].median()
            df[col].fillna(global_median, inplace=True)
            print(f"Used global median for {col} (country-wise imputation failed)")
    

    initial_rows = df.shape[0]
    df = df.dropna(subset=['Date'])
    dropped = initial_rows - df.shape[0]
    if dropped > 0:
        print(f"Dropped {dropped} rows with invalid dates.")
    
    # Final check
    total_missing = df[num_cols].isnull().sum().sum()
    print(f"Missing values after imputation: {total_missing}")
    return df

# Pattren detection

def add_time_features_if_seasonal(df: pd.DataFrame) -> pd.DataFrame:
    df_temp = df.copy()
    df_temp['Month'] = df_temp['Date'].dt.month
    
    monthly_aqi = df_temp.groupby('Month').apply(
        lambda x: calculate_aqi(
            x['PM2.5'].median(),
            x['PM10'].median(),
            x['NO2'].median(),
            x['SO2'].median(),
            x['CO'].median(),
            x['O3'].median()
        )
    )
    
    # Doing sin cos imputation by dropping date column and adding 4 more columns

    if monthly_aqi.max() - monthly_aqi.min() > 10:
        print("Seasonality detected adding cyclical time features.")
        df['Days_since_start'] = (df['Date'] - df['Date'].min()).dt.days
        df['Month_sin'] = np.sin(2 * np.pi * df['Date'].dt.month / 12)
        df['Month_cos'] = np.cos(2 * np.pi * df['Date'].dt.month / 12)
        df['Weekday_sin'] = np.sin(2 * np.pi * df['Date'].dt.weekday / 7)
        df['Weekday_cos'] = np.cos(2 * np.pi * df['Date'].dt.weekday / 7)
    else:
        print("No strong seasonality skipping cyclical features.")
        df['Days_since_start'] = (df['Date'] - df['Date'].min()).dt.days
    
    return df

# Creating AQI Categories

def create_proper_aqi_category(df: pd.DataFrame) -> pd.DataFrame:
    print("Computing AQI from all 6 pollutants (US EPA standard)...")
    df['AQI'] = df.apply(
        lambda row: calculate_aqi(
            row['PM2.5'], row['PM10'], row['NO2'],
            row['SO2'], row['CO'], row['O3']
        ), axis=1
    )
    df['AQI_Category'] = df['AQI'].apply(aqi_to_category)
    
    print("\n AQI Category Distribution:")
    print(df['AQI_Category'].value_counts().sort_index())
    
    # Plot
    order = ['Good', 'Slightly Unhealthy', 'Unhealthy', 'Hazardous']
    counts = df['AQI_Category'].value_counts().reindex(order, fill_value=0)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=counts.index, y=counts.values, palette='coolwarm')
    plt.title("Distribution of AQI Categories")
    plt.xlabel("AQI Category")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    
    return df

# Scaling Features -> Standard scaling (z-score)

def scale_features_unified(df: pd.DataFrame) -> pd.DataFrame:
    df_scaled = df.copy()
    
    model_features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'Temperature', 'Humidity', 'Wind Speed']
    
    scaler = StandardScaler()
    df_scaled[model_features] = scaler.fit_transform(df_scaled[model_features])
    
    # Deleting everything else for training
    columns_to_keep = model_features + ['AQI_Category', 'City', 'Country']
    df_scaled = df_scaled[columns_to_keep]
    
    print("Only 9 core features retained for modeling.")
    return df_scaled

# Models Training

def get_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='mlogloss'),
        "Linear SVM": LinearSVC(random_state=42, max_iter=2000, class_weight='balanced'),
        "Logistic Regression": LogisticRegression(solver='saga', random_state=42, max_iter=1000, class_weight='balanced', penalty='l2'),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, weights='distance'),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(50, 25), activation='relu', solver='adam', max_iter=500, random_state=42, early_stopping=True)
    }

def evaluate_model(model, name, X_train, X_test, y_train, y_test, class_names):
    print(f"\n{'='*60}\n {name}\n{'='*60}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'F1-Macro': f1_score(y_test, y_pred, average='macro'),
        'Precision-Macro': precision_score(y_test, y_pred, average='macro'),
        'Recall-Macro': recall_score(y_test, y_pred, average='macro')
    }
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    
    # Confusion matrix
    plt.figure(figsize=(8,6))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix – {name}')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.xticks(rotation=45); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    return {**{'Model': name}, **metrics}

def train_and_evaluate_models(df_model, class_names):
    model_features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'Temperature', 'Humidity', 'Wind Speed']

    X = df_model[model_features]
    y = df_model['AQI_Category']
    
    # Splitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # GUI
    joblib.dump(scaler, 'feature_scaler.pkl')
    
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    joblib.dump(le, 'label_encoder.pkl')
    
    print(f"Training on {X_train_scaled.shape[0]} samples, {X_train_scaled.shape[1]} features")
    print(f"Features: {list(X.columns)}")
    
    # Train models
    results = []
    for name, model in get_models().items():
        result = evaluate_model(model, name, X_train_scaled, X_test_scaled, y_train_enc, y_test_enc, class_names)
        results.append(result)
    

    results_df = pd.DataFrame(results)
    print("\n" + "="*80 + "\n MODEL COMPARISON\n" + "="*80)
    print(results_df.round(4).to_string(index=False))
    
    print("\n Saving all trained models for GUI...")
    for name in get_models().keys():
        print(f"Training {name} for saving...")
        model = get_models()[name]
        model.fit(X_train_scaled, y_train_enc)
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, f'model_{safe_name}.pkl')
    
    # Feature importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(X_train_scaled, y_train_enc)
    feat_imp = pd.Series(rf.feature_importances_, index=model_features).sort_values(ascending=False)
    plt.figure(figsize=(10,6))
    feat_imp.head(10).plot(kind='barh', color='teal')
    plt.title('Top 10 Feature Importances')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.show()
    
    return results_df, feat_imp

# EDA

def perform_eda(df):    
    pollutants = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
    
    # Univariate Analysis
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, col in enumerate(pollutants):
        sns.histplot(df[col], kde=True, ax=axes[i], color='skyblue')
        axes[i].set_title(f'Distribution of {col}')
    plt.tight_layout()
    plt.show()
    
    # Bivariate Analaysis
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    aqi_order = ['Good', 'Slightly Unhealthy', 'Unhealthy', 'Hazardous']
    for i, col in enumerate(pollutants):
        sns.boxplot(data=df, x='AQI_Category', y=col, ax=axes[i], palette='viridis', order=aqi_order)
        axes[i].set_title(f'{col} vs AQI Category')
        axes[i].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.show()
    
    # Correlation Matrix
    numeric_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'Temperature', 'Humidity', 'Wind Speed']
    plt.figure(figsize=(10, 8))
    corr = df[numeric_cols].corr()
    sns.heatmap(
        corr, 
        annot=True, 
        cmap='coolwarm', 
        fmt='.2f',
        square=True,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 9}
    )
    plt.title('Correlation Matrix of Numerical Features', fontsize=13, pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    # d. Comparative Analysis
    
    # Cities
    top_cities = df.groupby('City')['AQI'].median().nlargest(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_cities.values, y=top_cities.index, palette='rocket')
    plt.title('Top 10 Cities by Median AQI')
    plt.xlabel('Median AQI')
    plt.tight_layout()
    plt.show()
    
    # Countries
    top_countries = df.groupby('Country')['AQI'].median().nlargest(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_countries.values, y=top_countries.index, palette='magma')
    plt.title('Top 10 Countries by Median AQI')
    plt.xlabel('Median AQI')
    plt.tight_layout()
    plt.show()
    
    # Cyclic Pattrens
    df['Month'] = df['Date'].dt.month
    monthly_aqi = df.groupby('Month')['AQI'].mean()
    plt.figure(figsize=(10, 5))
    monthly_aqi.plot(kind='line', marker='o', color='green')
    plt.title('Average AQI by Month')
    plt.xlabel('Month')
    plt.ylabel('Average AQI')
    plt.xticks(range(1, 13))
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    df.drop('Month', axis=1, inplace=True)
    print("Full EDA completed.")

def main():
    df = load_data('global_air_quality_data_10000.csv')
    print("Initial data types:")
    print(df.dtypes)
    
    df = convert_and_validate_dates(df)
    validate_data_ranges(df)
    df = handle_outliers_iqr(df)
    df = deduplicate_and_check_nulls(df)
    df = handle_missing_values(df)
    

    # EDA
    df = add_time_features_if_seasonal(df)
    df = create_proper_aqi_category(df)
    print("Final AQI classes:", df['AQI_Category'].unique())
    
    perform_eda(df)
    
    df.to_csv('global_air_quality_cleaned.csv', index=False)
    print(" Cleaned data (with time features) saved.")
    
    # Dataset for training
    model_features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'Temperature', 'Humidity', 'Wind Speed']
    df_model = df[model_features + ['AQI_Category']].copy()
    
    class_names = ['Good', 'Slightly Unhealthy', 'Unhealthy', 'Hazardous']
    train_and_evaluate_models(df_model, class_names)
    
if __name__ == "__main__":
    main()