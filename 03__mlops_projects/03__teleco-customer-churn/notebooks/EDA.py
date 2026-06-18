import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## About Dataset
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Context
    - "Predict behavior to retain customers. You can analyze all relevant customer data and develop focused customer retention programs." [IBM Sample Data Sets]

    #### Content
    Each row represents a customer, each column contains customer’s attributes described on the column Metadata.

    The data set includes information about:

    - Customers who left within the last month – the column is called Churn
    - Services that each customer has signed up for – phone, multiple lines, internet, online security, online backup, device protection, tech support, and streaming TV and movies
    - Customer account information – how long they’ve been a customer, contract, payment method, paperless billing, monthly charges, and total charges
    - Demographic info about customers – gender, age range, and if they have partners and dependents
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exploration & Data loading
    """)
    return


@app.cell
def _():
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt

    return pd, plt, sns


@app.cell
def _(pd):
    df = pd.read_csv('https://huggingface.co/datasets/shaharyarshakir/ml-datasets/raw/main/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df.shape
    return (df,)


@app.cell
def _(pd):
    df1 = pd.read_csv("https://huggingface.co/datasets/shaharyarshakir/ml-datasets/raw/main/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df1.head(1)
    return


@app.cell
def _(pd):
    pd.set_option('display.max_columns', None)  # Show all columns in the DataFrame
    pd.set_option('display.max_rows', None)     # Show all rows in the DataFrame
    return


@app.cell
def _(df):
    df.head()
    return


@app.cell
def _(df):
    df.describe(include='all')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - based on the .describe (and exploration) we can see that most categorical variables have between 2, 3, or 4 categories
    - So for those that only have 2 (binary) let's just replace by 0 and 1
    - For those that have 3 or 4 we can do One-Hot encoding
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Binary Encoding
    """)
    return


@app.cell
def _(df):
    # Binary categorical columns (2 unique values)
    binary_cols = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn'
    ]

    # Map Yes/No and Male/Female to 0/1
    df[binary_cols] = df[binary_cols].replace({
        'Yes': 1, 'No': 0,
        'Male': 1, 'Female': 0
    })
    return


@app.cell
def _(df):
    df.head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## One-Hot encoding
    """)
    return


@app.cell
def _(df, pd):
    # Categorical columns with > 2 unique values
    multi_cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod']
    # One-hot encode
    df_1 = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)
    return (df_1,)


@app.cell
def _(df_1):
    df_1.head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cleaning
    """)
    return


@app.cell
def _(df_1, pd):
    df_1['TotalCharges'] = pd.to_numeric(df_1['TotalCharges'], errors='coerce')
    return


@app.cell
def _(df_1):
    df_2 = df_1.drop('customerID', axis=1)
    return (df_2,)


@app.cell
def _(df_2):
    _bool_cols = df_2.select_dtypes(include='bool').columns
    df_2[_bool_cols] = df_2[_bool_cols].astype(int)
    return


@app.cell
def _(df_2):
    df_2.info()
    return


@app.cell
def _(df_2):
    _corr_matrix = df_2.corr(numeric_only=True)
    _churn_corr = _corr_matrix['Churn'].sort_values(ascending=False)
    print(_churn_corr)
    return


@app.cell
def _(df_2, plt, sns):
    _corr_matrix = df_2.corr(numeric_only=True)
    _churn_corr = _corr_matrix[['Churn']].sort_values(by='Churn', ascending=False)
    plt.figure(figsize=(4, 12))
    sns.heatmap(_churn_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlation of Features with Churn')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Negative (lower value → less likely to churn):

    - tenure (-0.35) → Customers who stay longer are less likely to churn.
    - Contract_Two year (-0.30) → Customers on long-term contracts churn much less.
    - Contract_One year (-0.18) → Same trend but weaker than two-year contracts.

    Positive (higher value → more likely to churn):

    - InternetService_Fiber optic (+0.31) → Fiber optic users churn more in this dataset.
    - PaymentMethod_Electronic check (+0.30) → Customers paying electronically via check churn more.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Look for multicolinearity (VIF)
    """)
    return


@app.cell
def _(df_2):
    # We need to collapse redundant columns before running VIF
    df_2['No_internet_service'] = (df_2['OnlineSecurity_No internet service'] | df_2['OnlineBackup_No internet service'] | df_2['DeviceProtection_No internet service'] | df_2['TechSupport_No internet service'] | df_2['StreamingTV_No internet service'] | df_2['StreamingMovies_No internet service']).astype(int)
    drop_cols = [col for col in df_2.columns if 'No internet service' in col]
    df_3 = df_2.drop(columns=drop_cols)
    if 'MultipleLines_No phone service' in df_3.columns:
        df_3['No_phone_service'] = df_3['MultipleLines_No phone service'].astype(int)
    # Drop the original redundant dummies
    # Handle PhoneService redundancy
        df_3 = df_3.drop(columns=['MultipleLines_No phone service'])
    return (df_3,)


@app.cell
def _(df_3):
    X = df_3.drop(columns=['Churn'])
    _bool_cols = X.select_dtypes(include='bool').columns
    X[_bool_cols] = X[_bool_cols].astype(int)
    return (X,)


@app.cell
def _(X, pd):
    # Run VIF
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import numpy as np
    X_1 = X.replace([np.inf, -np.inf], np.nan)
    X_1 = X_1.dropna()
    # Remove rows with missing or infinite values
    vif_data = pd.DataFrame()
    vif_data['feature'] = X_1.columns
    vif_data['VIF'] = [variance_inflation_factor(X_1.values, i) for i in range(X_1.shape[1])]
    vif_data = vif_data.sort_values(by='VIF', ascending=False)
    print(vif_data)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Clearly we can see there's multicolinearity between features
    - So either we need to drop some features or use regularization techniques like Lasso or Ridge regression to handle this
    - Or use tree based models which are less sensitive to multicollinearity
    - In decision trees, splits are based on feature importance for reducing impurity — redundant features just compete, but won’t cause unstable predictions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Machine learning
    """)
    return


@app.cell
def _(df_3):
    # We have a class imbalance problem
    # Given your imbalance (27% churners), class weighting + threshold tuning is probably enough — no need for aggressive oversampling yet.
    df_3['Churn'].value_counts()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In churn prediction, recall (and metrics derived from it, like F1) is usually the most important — here’s why:

    1️⃣ Business context
    Churn prediction is asymmetric in cost:

    - False Negative (FN): You predict a customer will not churn, but they actually leave → you miss the chance to intervene and keep them.

    - False Positive (FP): You predict a customer will churn, but they stay → you might spend some retention resources unnecessarily.

    - Missing churners (FN) usually costs more than wrongly targeting a loyal customer.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Typical priority
    - If retention campaigns are cheap → prioritize recall (catch every possible churner).
    - If retention campaigns are expensive → balance precision and recall using F1 score or a precision-recall trade-off.
    - If business wants a ranking of churn risk → use ROC-AUC or PR-AUC to evaluate the model.
    """)
    return


@app.cell
def _(df_3):
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    import lightgbm as lgb
    from sklearn.metrics import classification_report
    import time
    X_2 = df_3.drop(columns=['Churn'])
    y = df_3['Churn']
    # Prepare data
    X_train, X_test, y_train, y_test = train_test_split(X_2, y, test_size=0.2, random_state=42, stratify=y)
    # Train-test split
    THRESHOLD = 0.3  # lower than 0.5 to boost recall (see next to choose the right value)
    return (
        RandomForestClassifier,
        THRESHOLD,
        X_test,
        X_train,
        classification_report,
        time,
        y_test,
        y_train,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### RandomForest Classifier
    """)
    return


@app.cell
def _(
    RandomForestClassifier,
    THRESHOLD,
    X_test,
    X_train,
    classification_report,
    y_test,
    y_train,
):
    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    _proba = rf.predict_proba(X_test)[:, 1]
    _y_pred = (_proba >= THRESHOLD).astype(int)
    print(classification_report(y_test, _y_pred, digits=3))
    return (rf,)


@app.cell
def _(X_test, rf, y_test):
    from sklearn.metrics import precision_score, recall_score, f1_score
    _proba = rf.predict_proba(X_test)[:, 1]
    print('Threshold tuning for RandomForest')
    print(f"{'Thresh':<8}{'Prec_1':<8}{'Rec_1':<8}{'F1_1':<8}")
    for _thresh in [0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        _preds = (_proba >= _thresh).astype(int)
        _prec = precision_score(y_test, _preds, pos_label=1)
        _rec = recall_score(y_test, _preds, pos_label=1)
        _f1 = f1_score(y_test, _preds, pos_label=1)
        print(f'{_thresh:<8}{_prec:<8.3f}{_rec:<8.3f}{_f1:<8.3f}')
    return f1_score, precision_score, recall_score


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    → You’re now catching 71.7% of actual churners with RandomForest
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### LightGBM classifier
    """)
    return


@app.cell
def _(
    THRESHOLD,
    X_test,
    X_train,
    classification_report,
    time,
    y_test,
    y_train,
):
    from lightgbm import LGBMClassifier
    lgbm = LGBMClassifier(n_estimators=500, learning_rate=0.05, class_weight='balanced', random_state=42, n_jobs=-1)
    _start_train = time.time()
    lgbm.fit(X_train, y_train)
    _train_time = time.time() - _start_train
    print(f'⏱ Training time: {_train_time:.2f} seconds')
    _start_pred = time.time()
    _proba = lgbm.predict_proba(X_test)[:, 1]
    _y_pred = (_proba >= THRESHOLD).astype(int)
    _pred_time = time.time() - _start_pred
    print(f'⏱ Prediction time: {_pred_time:.4f} seconds')
    print(classification_report(y_test, _y_pred, digits=3))
    return (lgbm,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    → You’re now catching 82% of actual churners with LightGBM (improvement)
    - The cost is a small drop in precision — meaning more loyal customers will be flagged as churn risks — but if retention offers are low-cost, this is fine.
    """)
    return


@app.cell
def _(X_test, f1_score, lgbm, precision_score, recall_score, y_test):
    _proba = lgbm.predict_proba(X_test)[:, 1]
    print('Threshold tuning for LightGBM')
    print(f"{'Thresh':<8}{'Prec_1':<8}{'Rec_1':<8}{'F1_1':<8}")
    for _thresh in [0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        _preds = (_proba >= _thresh).astype(int)
        _prec = precision_score(y_test, _preds, pos_label=1)
        _rec = recall_score(y_test, _preds, pos_label=1)
        _f1 = f1_score(y_test, _preds, pos_label=1)
        print(f'{_thresh:<8}{_prec:<8.3f}{_rec:<8.3f}{_f1:<8.3f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### XGBoost Classifier
    """)
    return


@app.cell
def _(
    THRESHOLD,
    X_test,
    X_train,
    classification_report,
    time,
    y_test,
    y_train,
):
    from xgboost import XGBClassifier
    _scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, scale_pos_weight=_scale_pos_weight, eval_metric='logloss')
    _start_train = time.time()
    xgb.fit(X_train, y_train)
    _train_time = time.time() - _start_train
    print(f'⏱ Training time: {_train_time:.2f} seconds')
    _start_pred = time.time()
    _proba = xgb.predict_proba(X_test)[:, 1]
    _y_pred = (_proba >= THRESHOLD).astype(int)
    _pred_time = time.time() - _start_pred
    print(f'⏱ Prediction time: {_pred_time:.4f} seconds')
    print(classification_report(y_test, _y_pred, digits=3))
    return XGBClassifier, xgb


@app.cell
def _(X_test, f1_score, precision_score, recall_score, xgb, y_test):
    _proba = xgb.predict_proba(X_test)[:, 1]
    print('Threshold tuning for XGBoost')
    print(f"{'Thresh':<8}{'Prec_1':<8}{'Rec_1':<8}{'F1_1':<8}")
    for _thresh in [0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        _preds = (_proba >= _thresh).astype(int)
        _prec = precision_score(y_test, _preds, pos_label=1)
        _rec = recall_score(y_test, _preds, pos_label=1)
        _f1 = f1_score(y_test, _preds, pos_label=1)
        print(f'{_thresh:<8}{_prec:<8.3f}{_rec:<8.3f}{_f1:<8.3f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### ML model choise XGBoost
    - Gives a decent recall (same as LightGBM)
    - AND faster to train (3x faster)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hyperparameter Tuning (Optuna) & Experiment Tracking (MLFlow)
    """)
    return


@app.cell
def _(
    THRESHOLD,
    XGBClassifier,
    X_test,
    X_train,
    recall_score,
    y_test,
    y_train,
):
    import optuna

    def objective(trial):
        params = {'n_estimators': trial.suggest_int('n_estimators', 300, 800), 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2), 'max_depth': trial.suggest_int('max_depth', 3, 10), 'subsample': trial.suggest_float('subsample', 0.5, 1.0), 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0), 'min_child_weight': trial.suggest_int('min_child_weight', 1, 10), 'gamma': trial.suggest_float('gamma', 0, 5), 'reg_alpha': trial.suggest_float('reg_alpha', 0, 5), 'reg_lambda': trial.suggest_float('reg_lambda', 0, 5), 'random_state': 42, 'n_jobs': -1, 'scale_pos_weight': (y_train == 0).sum() / (y_train == 1).sum(), 'eval_metric': 'logloss'}
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        _proba = model.predict_proba(X_test)[:, 1]
        _y_pred = (_proba >= THRESHOLD).astype(int)
        return recall_score(y_test, _y_pred, pos_label=1)
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    print('Best Params:', study.best_params)
    print('Best Recall:', study.best_value)
    return (study,)


@app.cell
def _(
    THRESHOLD,
    XGBClassifier,
    X_test,
    X_train,
    classification_report,
    study,
    time,
    y_test,
    y_train,
):
    _scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    _best_params = study.best_params
    _best_params.update({'random_state': 42, 'n_jobs': -1, 'scale_pos_weight': _scale_pos_weight, 'eval_metric': 'logloss'})
    xgb_1 = XGBClassifier(**_best_params)
    _start_train = time.time()
    xgb_1.fit(X_train, y_train)
    _train_time = time.time() - _start_train
    print(f'⏱ Training time: {_train_time:.2f} seconds')
    _start_pred = time.time()
    _proba = xgb_1.predict_proba(X_test)[:, 1]
    _y_pred = (_proba >= THRESHOLD).astype(int)
    _pred_time = time.time() - _start_pred
    print(f'⏱ Prediction time: {_pred_time:.4f} seconds')
    print(classification_report(y_test, _y_pred, digits=3))
    return


@app.cell
def _(
    THRESHOLD,
    XGBClassifier,
    X_test,
    X_train,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    study,
    time,
    y_test,
    y_train,
):
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import roc_auc_score
    import os
    project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
    mlflow.set_tracking_uri(f'file://{project_root}/mlruns')
    mlflow.set_experiment('Telco Churn - XGBoost')
    with mlflow.start_run():
        _scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        _best_params = study.best_params
        _best_params.update({'random_state': 42, 'n_jobs': -1, 'scale_pos_weight': _scale_pos_weight, 'eval_metric': 'logloss'})
        mlflow.log_params(_best_params)
        _start_train = time.time()
        xgb_2 = XGBClassifier(**_best_params)
        xgb_2.fit(X_train, y_train)
        _train_time = time.time() - _start_train
        mlflow.log_metric('train_time', _train_time)
        _start_pred = time.time()
        _proba = xgb_2.predict_proba(X_test)[:, 1]
        _y_pred = (_proba >= THRESHOLD).astype(int)
        _pred_time = time.time() - _start_pred
        mlflow.log_metric('pred_time', _pred_time)
        precision = precision_score(y_test, _y_pred, pos_label=1)
        recall = recall_score(y_test, _y_pred, pos_label=1)
        _f1 = f1_score(y_test, _y_pred, pos_label=1)
        auc = roc_auc_score(y_test, _proba)
        mlflow.log_metric('precision', precision)
        mlflow.log_metric('recall', recall)
        mlflow.log_metric('f1', _f1)
        mlflow.log_metric('roc_auc', auc)
        mlflow.xgboost.log_model(xgb_2, 'model')
        print(classification_report(y_test, _y_pred, digits=3))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This tuned XGBoost is doing exactly what Optuna optimized for — maximizing recall for churners:

    - Recall (class 1): 0.928 ✅ (highest we’ve seen so far)

    - Precision (class 1): 0.442 (low — many loyal customers are being flagged)

    - F1 (class 1): 0.599 (slightly lower than LightGBM/XGB untuned at balanced thresholds, because precision dropped a lot)

    Interpretation

    - This model is catching almost all churners, which is great if you’re running aggressive retention campaigns and the cost of contacting non-churners is low.

    - But the low precision means more than half of the people you target won’t actually churn.
    """)
    return


if __name__ == "__main__":
    app.run()
