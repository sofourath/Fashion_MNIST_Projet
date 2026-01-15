from xgboost import XGBClassifier
from model import Model

class XGBoostModel(Model):
    def __init__(self):
        estimator = XGBClassifier(objective='multi:softmax', num_class=10, eval_metric='mlogloss')
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.1, 0.01],
            'subsample': [0.8, 1.0]
        }
        super().__init__(estimator, param_grid)

if __name__ == "__main__":
    model = XGBoostModel()
    model.train()
    model.evaluate()