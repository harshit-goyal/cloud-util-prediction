from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

def get_models(random_state=42):
    return {
        'LinearRegression': LinearRegression(),
        'RandomForest': RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1)
    }
