import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

FILE_PATH = "/Users/tanabeeito/Desktop/卒業研究/result/Brarray_result/N=1024/result.csv"
FEATURE_COLS = ["Irmp", "frmp", "amp", "phase", "coherence", "q_mean", "Vloop"]
TARGET_COL = "valid"

def apply_custom_filters(df, configs):
    dff = df.copy()
    for config in configs:
        col = config["feature"]
        if config["type"] == "range":
            dff = dff[(dff[col] >= config["min"]) & (dff[col] <= config["max"])]
        elif config["type"] == "percentile":
            rate = config["rate"]
            if config["mode"] == "top":
                threshold = dff[col].quantile(1 - rate)
                dff = dff[dff[col] >= threshold]
            elif config["mode"] == "bottom":
                threshold = dff[col].quantile(rate)
                dff = dff[dff[col] <= threshold]
    return dff

def run_ml_iteration(df_sub):
    X = df_sub[FEATURE_COLS]
    y = df_sub[TARGET_COL]
    
    if len(y.unique()) < 2: 
        return None 

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight={0: 1, 1: 4})
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1  = f1_score(y_test, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    importances = clf.feature_importances_

    return [acc, pre, rec, f1, tn, fp, fn, tp] + list(importances)

def calc_one_condition(filter_configs):

    df_raw = pd.read_csv(FILE_PATH)

    # クレンジング
    threshold = df_raw["sudden_change"].quantile(0.5)
    df_base = df_raw[
        (df_raw["plasma"] == 1) &
        (df_raw["Irmp"] != 0) &
        (df_raw["sudden_change"] <= threshold)# &
        #(df_raw["sudden_change"] > 17) &
        #(df_raw["sudden_change"] < 18)
        ].copy()

    # フィルタ適用
    df_filtered = apply_custom_filters(df_base, filter_configs)
    
    if len(df_filtered) == 0:
        print(f"条件 {filter_configs} : データが0件のためスキップ")
        return

    rate = df_filtered[TARGET_COL].mean()

    if len(df_filtered) < 20 or len(df_filtered[TARGET_COL].unique()) < 2:
        print(f"【スキップ】条件: {filter_configs}")
        print(f"  データ不足 or クラス1種類 (N={len(df_filtered)})")
        return
    else:
        ITERATIONS = 100 # 計算回数
        all_metrics = []

        for i in range(ITERATIONS):
            res = run_ml_iteration(df_filtered)
            if res is not None:
                all_metrics.append(res)

        if not all_metrics: return

        column_names = ["Accuracy", "Precision", "Recall", "F1", "TN", "FP", "FN", "TP"] + [f"Imp_{c}" for c in FEATURE_COLS]
        res_df = pd.DataFrame(all_metrics, columns=column_names)
        means = res_df.mean()
        importance_list = []
        for c in FEATURE_COLS:
            importance_list.append(f"{c}: {means[f'Imp_{c}']:.4f}")

        print(f"【条件】: {filter_configs}")
        print(f"  データ数: {len(df_filtered)}",
              f"崩壊率: {rate:.3f}",
              f"Accuracy : {means['Accuracy']:.4f}",
              f"Precision: {means['Precision']:.4f}",
              f"Recall: {means['Recall']:.4f}",
              f"F1 Score : {means['F1']:.4f}",
              f":{means['TN']:.1f}",
              f"FP:{means['FP']:.1f}",
              f"FN:{means['FN']:.1f}",
              f"TP:{means['TP']:.1f}",
              "    " + " / ".join(importance_list))
        print(" ")



TEST_PATTERNS = [

    [],

    #[{"feature": "amp", "type": "percentile", "mode": "top", "rate": 0.5}],
    #[{"feature": "amp", "type": "percentile", "mode": "bottom", "rate": 0.5}],

    #[{"feature": "coherence", "type": "range", "min": 0.0, "max": 0.5}],
    #[{"feature": "coherence", "type": "range", "min": 0.5, "max": 1.0}],

    #[{"feature": "q_mean", "type": "percentile", "mode": "top", "rate": 0.5}],
    #[{"feature": "q_mean", "type": "percentile", "mode": "bottom", "rate": 0.5}],

]

for i, config in enumerate(TEST_PATTERNS):
    calc_one_condition(config)
