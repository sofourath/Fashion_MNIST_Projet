from sklearn.tree import DecisionTreeClassifier
from model import Model

class DecisionTreeModel(Model):
    def __init__(self):
        estimator = DecisionTreeClassifier(random_state=42)
        param_grid = {'max_depth': [None, 10, 20]}
        super().__init__(estimator, param_grid)

if __name__ == "__main__":
    model = DecisionTreeModel()
    model.train()
    model.evaluate()