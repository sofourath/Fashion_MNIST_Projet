from sklearn.neural_network import MLPClassifier
from model import Model

class MLPModel(Model):
    def __init__(self):
        estimator = MLPClassifier(random_state=1)
        param_grid = {
            'hidden_layer_sizes': [(50,), (100,), (100, 50)],
            'activation': ['relu', 'logistic'],
            'solver': ['adam'],
            'learning_rate_init': [0.001, 0.01],
            'max_iter': [500, 1000]
        }
        super().__init__(estimator, param_grid)

if __name__ == "__main__":
    model = MLPModel()
    model.train()
    model.evaluate()