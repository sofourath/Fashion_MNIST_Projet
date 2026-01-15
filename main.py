from decision_tree import DecisionTreeModel
from my_mlp import MLPModel
from my_svm import SVMModel
from my_xgboost import XGBoostModel

def run_model(model_class, name):
    print(f"\n=== {name} ===")
    model = model_class()
    print(f"Données chargées: Train {model.X_train.shape}, Test {model.X_test.shape}")
    model.train()
    model.evaluate()

if __name__ == "__main__":
    run_model(DecisionTreeModel, "Arbre de décision")
    run_model(MLPModel, "MLP")
    run_model(SVMModel, "SVM")
    run_model(XGBoostModel, "XGBoost")