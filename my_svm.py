from sklearn.svm import SVC
from model import Model

class SVMModel(Model):
    def __init__(self):
        estimator = SVC()
        param_grid = {
            'C': [1, 5, 10, 50],
            'gamma': ['scale', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'linear']
        }
        super().__init__(estimator, param_grid)

if __name__ == "__main__":
    model = SVMModel()
    model.train()
    model.evaluate()