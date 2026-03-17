import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor

def train_models(df):
    y = df['Dissolved Oxygen']
    X = df.drop(columns=['Dissolved Oxygen', 'Timestamp'])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    y_pred_lr = lr.predict(X_test_sc)

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    # XGBoost
    xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)

    results = {
        'Linear Regression': {
            'r2': r2_score(y_test, y_pred_lr),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_lr)),
            'y_pred': y_pred_lr
        },
        'Random Forest': {
            'r2': r2_score(y_test, y_pred_rf),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_rf)),
            'y_pred': y_pred_rf,
            'model': rf,
            'feature_names': X.columns.tolist()
        },
        'XGBoost': {
            'r2': r2_score(y_test, y_pred_xgb),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_xgb)),
            'y_pred': y_pred_xgb
        }
    }

    return results, y_test, X, scaler