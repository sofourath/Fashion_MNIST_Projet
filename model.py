from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV
from load_data import DataLoader

class Model(DataLoader):
    def __init__(self, estimator, param_grid=None, cv=5, n_jobs=-1, verbose=1, **data_kwargs):
        super().__init__(**data_kwargs)
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.is_trained = False
        self.best_estimator = None

    def train(self):
        if self.param_grid:
            grid_search = GridSearchCV(self.estimator, self.param_grid, cv=self.cv, n_jobs=self.n_jobs, verbose=self.verbose)
            grid_search.fit(self.X_train, self.y_train)
            self.best_estimator = grid_search.best_estimator_
            print(f"Meilleurs paramètres: {grid_search.best_params_}")
            print(f"Score CV: {grid_search.best_score_}")
        else:
            self.estimator.fit(self.X_train, self.y_train)
            self.best_estimator = self.estimator
        self.is_trained = True

    def predict(self, X_test=None):
        if X_test is None:
            X_test = self.X_test
        if not self.is_trained:
            raise ValueError("Le modèle n'est pas entraîné.")
        return self.best_estimator.predict(X_test)

    def evaluate(self, X_test=None, y_test=None):
        if X_test is None:
            X_test = self.X_test
        if y_test is None:
            y_test = self.y_test
        predictions = self.predict(X_test)
        print("Rapport de classification:")
        print(classification_report(y_test, predictions))
        print(f"Précision: {accuracy_score(y_test, predictions)}")
        print("Matrice de confusion:")
        print(confusion_matrix(y_test, predictions))
        return predictions