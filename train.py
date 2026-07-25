import os
import urllib.request
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

# Try importing xgboost, fallback if not installed
try:
    import xgboost as xgb
except ImportError:
    xgb = None

def download_datasets():
    print("Downloading and preparing datasets...")
    
    # 1. Diabetes Dataset
    # Plotly's repository contains a clean version of Pima Indians Diabetes CSV
    diabetes_url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    diabetes_path = "diabetes_temp.csv"
    if not os.path.exists(diabetes_path):
        urllib.request.urlretrieve(diabetes_url, diabetes_path)
    df_diabetes = pd.read_csv(diabetes_path)
    
    # 2. Heart Disease Dataset (UCI Cleveland)
    heart_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    heart_path = "heart_temp.csv"
    if not os.path.exists(heart_path):
        urllib.request.urlretrieve(heart_url, heart_path)
    
    cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    df_heart = pd.read_csv(heart_path, header=None, names=cols, na_values="?")
    # Impute missing values with median
    df_heart = df_heart.fillna(df_heart.median())
    # Convert target to binary: 0 = no disease, 1 = disease (target values 1,2,3,4 represent disease presence)
    df_heart['target'] = (df_heart['target'] > 0).astype(int)
    
    # 3. Breast Cancer Dataset (scikit-learn diagnostic)
    from sklearn.datasets import load_breast_cancer
    cancer_data = load_breast_cancer()
    # We want 10 features corresponding to the "mean" values (first 10 features of the dataset)
    X_cancer = cancer_data.data[:, :10]
    # In sklearn: 0 = malignant, 1 = benign. We flip this: 1 = malignant (disease), 0 = benign (healthy)
    y_cancer = 1 - cancer_data.target
    
    feature_names_cancer = [name.replace('mean ', '') for name in cancer_data.feature_names[:10]]
    df_cancer = pd.DataFrame(X_cancer, columns=feature_names_cancer)
    df_cancer['target'] = y_cancer

    return df_diabetes, df_heart, df_cancer

# Tree exporter for Random Forest (Classification Trees)
def export_rf_tree(tree, node_id=0):
    if tree.children_left[node_id] == -1: # Leaf node
        val = tree.value[node_id][0].tolist()
        s = sum(val)
        probs = [v / s for v in val]
        return {"leaf": True, "value": probs}
    else:
        return {
            "leaf": False,
            "feature_idx": int(tree.feature[node_id]),
            "threshold": float(tree.threshold[node_id]),
            "left": export_rf_tree(tree, tree.children_left[node_id]),
            "right": export_rf_tree(tree, tree.children_right[node_id])
        }

# Tree exporter for Gradient Boosting (Regression Trees)
def export_gb_tree(tree, node_id=0):
    if tree.children_left[node_id] == -1: # Leaf node
        # For a regression tree in sklearn GB, value is shape (1, 1) at leaf
        val = float(tree.value[node_id][0][0])
        return {"leaf": True, "value": val}
    else:
        return {
            "leaf": False,
            "feature_idx": int(tree.feature[node_id]),
            "threshold": float(tree.threshold[node_id]),
            "left": export_gb_tree(tree, tree.children_left[node_id]),
            "right": export_gb_tree(tree, tree.children_right[node_id])
        }

# Tree exporter for XGBoost
def parse_xgb_node(xgb_node, feature_map):
    if "leaf" in xgb_node:
        return {"leaf": True, "value": float(xgb_node["leaf"])}
    
    split_feature = xgb_node["split"]
    if split_feature in feature_map:
        feature_idx = feature_map[split_feature]
    else:
        try:
            feature_idx = int(split_feature[1:]) if split_feature.startswith('f') else int(split_feature)
        except ValueError:
            feature_idx = 0
            
    left_child = None
    right_child = None
    
    for child in xgb_node.get("children", []):
        if child["nodeid"] == xgb_node["yes"]:
            left_child = parse_xgb_node(child, feature_map)
        elif child["nodeid"] == xgb_node["no"]:
            right_child = parse_xgb_node(child, feature_map)
            
    return {
        "leaf": False,
        "feature_idx": feature_idx,
        "threshold": float(xgb_node["split_condition"]),
        "left": left_child,
        "right": right_child
    }

def verify_lr_math(model, X_scaled):
    coef = model.coef_[0]
    intercept = model.intercept_[0]
    sk_probs = model.predict_proba(X_scaled)[:, 1]
    
    man_probs = []
    for x in X_scaled:
        z = np.dot(x, coef) + intercept
        p = 1.0 / (1.0 + np.exp(-z))
        man_probs.append(p)
    man_probs = np.array(man_probs)
    
    max_diff = np.max(np.abs(sk_probs - man_probs))
    print(f"  LR Math Check: Max discrepancy = {max_diff:.8f}")
    return max_diff < 1e-5

def verify_svm_math(model, X_scaled):
    sv = model.support_vectors_
    dual_coef = model.dual_coef_[0]
    intercept = model.intercept_[0]
    gamma = model._gamma
    probA = model.probA_[0]
    probB = model.probB_[0]
    
    sk_probs = model.predict_proba(X_scaled)[:, 1]
    
    man_probs = []
    for x in X_scaled:
        z = intercept
        for i in range(len(sv)):
            dist_sq = np.sum((sv[i] - x) ** 2)
            z += dual_coef[i] * np.exp(-gamma * dist_sq)
        p = 1.0 / (1.0 + np.exp(probA * z + probB))
        man_probs.append(p)
    man_probs = np.array(man_probs)
    
    max_diff = np.max(np.abs(sk_probs - man_probs))
    print(f"  SVM Math Check: Max discrepancy = {max_diff:.8f}")
    return max_diff < 0.05

def verify_rf_math(model, X_scaled):
    sk_probs = model.predict_proba(X_scaled)[:, 1]
    trees = [export_rf_tree(est.tree_) for est in model.estimators_]
    
    def eval_tree(node, x):
        if node["leaf"]:
            return node["value"]
        if x[node["feature_idx"]] <= node["threshold"]:
            return eval_tree(node["left"], x)
        else:
            return eval_tree(node["right"], x)
            
    man_probs = []
    for x in X_scaled:
        tree_probs = [eval_tree(tree, x) for tree in trees]
        avg_prob = np.mean(tree_probs, axis=0)
        man_probs.append(avg_prob[1])
        
    max_diff = np.max(np.abs(sk_probs - np.array(man_probs)))
    print(f"  RF Math Check: Max discrepancy = {max_diff:.8f}")
    return max_diff < 1e-5

def verify_gb_math(model, X_scaled, gb_trees):
    sk_probs = model.predict_proba(X_scaled)[:, 1]
    
    def eval_gb_tree(node, x):
        if node["leaf"]:
            return node["value"]
        if x[node["feature_idx"]] <= node["threshold"]:
            return eval_gb_tree(node["left"], x)
        else:
            return eval_gb_tree(node["right"], x)
            
    prior_prob = model.init_.class_prior_[1]
    init_margin = np.log(prior_prob / (1.0 - prior_prob))
    learning_rate = model.learning_rate
    
    man_probs = []
    for x in X_scaled:
        val_sum = init_margin + sum(learning_rate * eval_gb_tree(tree, x) for tree in gb_trees)
        p = 1.0 / (1.0 + np.exp(-val_sum))
        man_probs.append(p)
        
    max_diff = np.max(np.abs(sk_probs - np.array(man_probs)))
    print(f"  GB Math Check: Max discrepancy = {max_diff:.8f}")
    return max_diff < 1e-4

def verify_xgb_math(model, X_scaled, feature_names):
    if xgb is None:
        return True
    sk_probs = model.predict_proba(X_scaled)[:, 1]
    
    booster = model.get_booster()
    dump_list = booster.get_dump(dump_format='json')
    feature_map = {name: idx for idx, name in enumerate(feature_names)}
    
    trees = []
    for dump in dump_list:
        tree_json = json.loads(dump)
        trees.append(parse_xgb_node(tree_json, feature_map))
        
    def eval_xgb_tree(node, x):
        if node["leaf"]:
            return node["value"]
        if x[node["feature_idx"]] <= node["threshold"]:
            return eval_xgb_tree(node["left"], x)
        else:
            return eval_xgb_tree(node["right"], x)
            
    man_probs = []
    for x in X_scaled:
        val_sum = sum(eval_xgb_tree(tree, x) for tree in trees)
        p = 1.0 / (1.0 + np.exp(-val_sum))
        man_probs.append(p)
        
    max_diff = np.max(np.abs(sk_probs - np.array(man_probs)))
    print(f"  XGB Math Check: Max discrepancy = {max_diff:.8f}")
    return max_diff < 1e-4

def get_roc_curve_data(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, probs)
    if len(fpr) > 30:
        indices = np.linspace(0, len(fpr) - 1, 30, dtype=int)
        fpr = fpr[indices]
        tpr = tpr[indices]
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist()
    }

def main():
    df_diabetes, df_heart, df_cancer = download_datasets()
    
    datasets_info = {
        "diabetes": {
            "df": df_diabetes,
            "target": "Outcome",
            "name": "Diabetes Prediction",
            "description": "Predict the risk of diabetes based on diagnostic measurements like glucose, blood pressure, BMI, etc. (Pima Indians Dataset).",
            "feature_details": [
                {"name": "Pregnancies", "label": "Pregnancies", "type": "number", "min": 0, "max": 17, "step": 1, "default": 1},
                {"name": "Glucose", "label": "Plasma Glucose Concentration (mg/dL)", "type": "number", "min": 0, "max": 200, "step": 1, "default": 117},
                {"name": "BloodPressure", "label": "Diastolic Blood Pressure (mm Hg)", "type": "number", "min": 0, "max": 122, "step": 1, "default": 72},
                {"name": "SkinThickness", "label": "Triceps Skin Fold Thickness (mm)", "type": "number", "min": 0, "max": 99, "step": 1, "default": 23},
                {"name": "Insulin", "label": "2-Hour Serum Insulin (mu U/ml)", "type": "number", "min": 0, "max": 846, "step": 1, "default": 30},
                {"name": "BMI", "label": "Body Mass Index (weight in kg/(height in m)^2)", "type": "number", "min": 0, "max": 67, "step": 0.1, "default": 32.0},
                {"name": "DiabetesPedigreeFunction", "label": "Diabetes Pedigree Function", "type": "number", "min": 0.08, "max": 2.42, "step": 0.001, "default": 0.372},
                {"name": "Age", "label": "Age (years)", "type": "number", "min": 21, "max": 81, "step": 1, "default": 29}
            ]
        },
        "heart": {
            "df": df_heart,
            "target": "target",
            "name": "Heart Disease Prediction",
            "description": "Evaluate the probability of cardiovascular disease using patient clinical test results (UCI Cleveland Dataset).",
            "feature_details": [
                {"name": "age", "label": "Age (years)", "type": "number", "min": 29, "max": 77, "step": 1, "default": 54},
                {"name": "sex", "label": "Sex", "type": "select", "options": [{"value": 1, "label": "Male"}, {"value": 0, "label": "Female"}], "default": 1},
                {"name": "cp", "label": "Chest Pain Type", "type": "select", "options": [{"value": 1, "label": "Typical Angina"}, {"value": 2, "label": "Atypical Angina"}, {"value": 3, "label": "Non-anginal Pain"}, {"value": 4, "label": "Asymptomatic"}], "default": 4},
                {"name": "trestbps", "label": "Resting Blood Pressure (mm Hg)", "type": "number", "min": 94, "max": 200, "step": 1, "default": 130},
                {"name": "chol", "label": "Serum Cholesterol (mg/dL)", "type": "number", "min": 126, "max": 564, "step": 1, "default": 240},
                {"name": "fbs", "label": "Fasting Blood Sugar > 120 mg/dL", "type": "select", "options": [{"value": 1, "label": "True"}, {"value": 0, "label": "False"}], "default": 0},
                {"name": "restecg", "label": "Resting Electrocardiographic Results", "type": "select", "options": [{"value": 0, "label": "Normal"}, {"value": 1, "label": "ST-T Wave Abnormality"}, {"value": 2, "label": "Left Ventricular Hypertrophy"}], "default": 0},
                {"name": "thalach", "label": "Maximum Heart Rate Achieved (bpm)", "type": "number", "min": 71, "max": 202, "step": 1, "default": 150},
                {"name": "exang", "label": "Exercise Induced Angina", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0},
                {"name": "oldpeak", "label": "ST Depression Induced by Exercise", "type": "number", "min": 0.0, "max": 6.2, "step": 0.1, "default": 0.0},
                {"name": "slope", "label": "Slope of the Peak Exercise ST Segment", "type": "select", "options": [{"value": 1, "label": "Upsloping"}, {"value": 2, "label": "Flat"}, {"value": 3, "label": "Downsloping"}], "default": 1},
                {"name": "ca", "label": "Number of Major Vessels (0-3)", "type": "select", "options": [{"value": 0, "label": "0"}, {"value": 1, "label": "1"}, {"value": 2, "label": "2"}, {"value": 3, "label": "3"}], "default": 0},
                {"name": "thal", "label": "Thalassemia Type", "type": "select", "options": [{"value": 3, "label": "Normal"}, {"value": 6, "label": "Fixed Defect"}, {"value": 7, "label": "Reversible Defect"}], "default": 3}
            ]
        },
        "breast": {
            "df": df_cancer,
            "target": "target",
            "name": "Breast Cancer Prediction",
            "description": "Classify cellular characteristics as benign or malignant based on fine needle aspirate digitized images (Wisconsin Diagnostic Breast Cancer).",
            "feature_details": [
                {"name": "radius", "label": "Mean Radius", "type": "number", "min": 6.0, "max": 29.0, "step": 0.01, "default": 14.12},
                {"name": "texture", "label": "Mean Texture", "type": "number", "min": 9.0, "max": 40.0, "step": 0.01, "default": 19.28},
                {"name": "perimeter", "label": "Mean Perimeter", "type": "number", "min": 43.0, "max": 189.0, "step": 0.1, "default": 91.96},
                {"name": "area", "label": "Mean Area", "type": "number", "min": 143.0, "max": 2501.0, "step": 1.0, "default": 654.8},
                {"name": "smoothness", "label": "Mean Smoothness", "type": "number", "min": 0.05, "max": 0.17, "step": 0.001, "default": 0.096},
                {"name": "compactness", "label": "Mean Compactness", "type": "number", "min": 0.01, "max": 0.35, "step": 0.001, "default": 0.104},
                {"name": "concavity", "label": "Mean Concavity", "type": "number", "min": 0.0, "max": 0.43, "step": 0.001, "default": 0.088},
                {"name": "concave points", "label": "Mean Concave Points", "type": "number", "min": 0.0, "max": 0.21, "step": 0.001, "default": 0.048},
                {"name": "symmetry", "label": "Mean Symmetry", "type": "number", "min": 0.1, "max": 0.31, "step": 0.001, "default": 0.181},
                {"name": "fractal dimension", "label": "Mean Fractal Dimension", "type": "number", "min": 0.04, "max": 0.1, "step": 0.001, "default": 0.062}
            ]
        }
    }
    
    output_js_data = {}
    
    for key, info in datasets_info.items():
        print(f"\n--- Processing Dataset: {info['name']} ---")
        df = info["df"]
        target_col = info["target"]
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        feature_names = X.columns.tolist()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        scaler_data = {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist()
        }
        
        models_dict = {}
        
        # 1. Logistic Regression
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(X_train_scaled, y_train)
        y_pred_lr = lr.predict(X_test_scaled)
        verify_lr_math(lr, X_test_scaled)
        
        models_dict["logistic_regression"] = {
            "type": "logistic_regression",
            "coef": lr.coef_.tolist(),
            "intercept": lr.intercept_.tolist(),
            "metrics": {
                "accuracy": float(accuracy_score(y_test, y_pred_lr)),
                "precision": float(precision_score(y_test, y_pred_lr)),
                "recall": float(recall_score(y_test, y_pred_lr)),
                "f1": float(f1_score(y_test, y_pred_lr)),
                "roc_auc": float(roc_auc_score(y_test, lr.predict_proba(X_test_scaled)[:, 1])),
                "roc_curve": get_roc_curve_data(lr, X_test_scaled, y_test)
            }
        }
        
        # 2. Support Vector Machine (RBF SVC)
        svm = SVC(kernel='rbf', probability=True, random_state=42)
        svm.fit(X_train_scaled, y_train)
        y_pred_svm = svm.predict(X_test_scaled)
        verify_svm_math(svm, X_test_scaled)
        
        models_dict["svm"] = {
            "type": "svm",
            "support_vectors": svm.support_vectors_.tolist(),
            "dual_coef": svm.dual_coef_.tolist(),
            "intercept": svm.intercept_.tolist(),
            "gamma": float(svm._gamma),
            "probA": float(svm.probA_[0]),
            "probB": float(svm.probB_[0]),
            "metrics": {
                "accuracy": float(accuracy_score(y_test, y_pred_svm)),
                "precision": float(precision_score(y_test, y_pred_svm)),
                "recall": float(recall_score(y_test, y_pred_svm)),
                "f1": float(f1_score(y_test, y_pred_svm)),
                "roc_auc": float(roc_auc_score(y_test, svm.predict_proba(X_test_scaled)[:, 1])),
                "roc_curve": get_roc_curve_data(svm, X_test_scaled, y_test)
            }
        }
        
        # 3. Random Forest
        rf = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42)
        rf.fit(X_train_scaled, y_train)
        y_pred_rf = rf.predict(X_test_scaled)
        verify_rf_math(rf, X_test_scaled)
        
        rf_trees = [export_rf_tree(est.tree_) for est in rf.estimators_]
        
        models_dict["random_forest"] = {
            "type": "random_forest",
            "trees": rf_trees,
            "metrics": {
                "accuracy": float(accuracy_score(y_test, y_pred_rf)),
                "precision": float(precision_score(y_test, y_pred_rf)),
                "recall": float(recall_score(y_test, y_pred_rf)),
                "f1": float(f1_score(y_test, y_pred_rf)),
                "roc_auc": float(roc_auc_score(y_test, rf.predict_proba(X_test_scaled)[:, 1])),
                "roc_curve": get_roc_curve_data(rf, X_test_scaled, y_test)
            }
        }
        
        # 4. XGBoost (or Fallback if missing)
        if xgb is not None:
            xgb_clf = xgb.XGBClassifier(n_estimators=50, max_depth=5, learning_rate=0.1, random_state=42, use_label_encoder=False, eval_metric='logloss')
            xgb_clf.fit(X_train_scaled, y_train)
            y_pred_xgb = xgb_clf.predict(X_test_scaled)
            verify_xgb_math(xgb_clf, X_test_scaled, feature_names)
            
            booster = xgb_clf.get_booster()
            dump_list = booster.get_dump(dump_format='json')
            feature_map = {name: idx for idx, name in enumerate(feature_names)}
            xgb_trees = []
            for dump in dump_list:
                tree_json = json.loads(dump)
                xgb_trees.append(parse_xgb_node(tree_json, feature_map))
                
            models_dict["xgboost"] = {
                "type": "xgboost",
                "trees": xgb_trees,
                "metrics": {
                    "accuracy": float(accuracy_score(y_test, y_pred_xgb)),
                    "precision": float(precision_score(y_test, y_pred_xgb)),
                    "recall": float(recall_score(y_test, y_pred_xgb)),
                    "f1": float(f1_score(y_test, y_pred_xgb)),
                    "roc_auc": float(roc_auc_score(y_test, xgb_clf.predict_proba(X_test_scaled)[:, 1])),
                    "roc_curve": get_roc_curve_data(xgb_clf, X_test_scaled, y_test)
                }
            }
        else:
            print("  XGBoost not installed. Training a scikit-learn GradientBoostingClassifier as fallback...")
            from sklearn.ensemble import GradientBoostingClassifier
            gb = GradientBoostingClassifier(n_estimators=50, max_depth=5, learning_rate=0.1, random_state=42)
            gb.fit(X_train_scaled, y_train)
            y_pred_gb = gb.predict(X_test_scaled)
            
            gb_trees = [export_gb_tree(est[0].tree_) for est in gb.estimators_]
            verify_gb_math(gb, X_test_scaled, gb_trees)
            
            prior_prob = float(gb.init_.class_prior_[1])
            init_margin = float(np.log(prior_prob / (1.0 - prior_prob)))
            
            models_dict["xgboost"] = {
                "type": "gradient_boosting", # JS logic will treat this specifically
                "trees": gb_trees,
                "learning_rate": 0.1,
                "init_margin": init_margin,
                "metrics": {
                    "accuracy": float(accuracy_score(y_test, y_pred_gb)),
                    "precision": float(precision_score(y_test, y_pred_gb)),
                    "recall": float(recall_score(y_test, y_pred_gb)),
                    "f1": float(f1_score(y_test, y_pred_gb)),
                    "roc_auc": float(roc_auc_score(y_test, gb.predict_proba(X_test_scaled)[:, 1])),
                    "roc_curve": get_roc_curve_data(gb, X_test_scaled, y_test)
                }
            }
            
        output_js_data[key] = {
            "name": info["name"],
            "description": info["description"],
            "features": feature_names,
            "feature_details": info["feature_details"],
            "scaler": scaler_data,
            "models": models_dict
        }

    # Write to JS file
    print("Writing models_data.js...")
    with open("models_data.js", "w") as f:
        f.write("// Auto-generated pre-trained models data\n")
        f.write("const MODELS_DATA = ")
        json.dump(output_js_data, f, indent=2)
        f.write(";\n")
        
    for temp in ["diabetes_temp.csv", "heart_temp.csv"]:
        if os.path.exists(temp):
            os.remove(temp)
            
    print("All tasks completed successfully!")

if __name__ == "__main__":
    main()
