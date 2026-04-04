

import pandas as pd
import numpy as np
import xgboost as xgb
import json, os, time

from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score, f1_score
)
from sklearn.preprocessing import LabelEncoder

# ==================================================
# CONFIG — edit paths if needed
# ==================================================
TRAIN_FILE   = "./main_train.csv"    # output of extract_features.py on train.csv (4M rows)
TEST_FILE    = "./main_test.csv"     # output of extract_features.py on test.csv (836k rows)
MODEL_FILE   = "phishing_model.json"
REPORT_FILE  = "eval_report.txt"

# Column names
URL_COL      = "url"
LABEL_COL    = "label"
TYPE_COL     = "type"       # attack-type column from segregate.py (drop before training)

# These are the 30 safe features from extract_features.py
# (update this list if you added/removed any features)
FEATURE_COLS = [
    "url_length", "is_long_url", "has_https", "has_ip", "has_punycode",
    "has_repeated_chars", "redirect_count", "num_encoded_chars",
    "domain_length", "domain_digit_ratio", "domain_entropy",
    "domain_starts_with_digit", "max_digit_seq", "vowel_ratio",
    "hyphen_count", "is_hex_domain", "tld_len",
    "subdomain_depth", "dot_count", "dash_count",
    "path_length", "path_depth", "path_entropy", "has_query",
    "num_digits", "num_special_chars", "url_digit_ratio",
    "url_special_ratio", "url_entropy",
    # Content signals (added back — real phishing indicators)
    "has_cred_word", "cred_word_count", "brand_in_subdomain",
    "brand_in_path", "is_suspicious_tld", "is_free_host", "has_at_sign",
]

# XGBoost hyperparameters
# n_estimators / learning_rate / max_depth are the main knobs
PARAMS = {
    "n_estimators"      : 500,
    "learning_rate"     : 0.05,
    "max_depth"         : 7,
    "subsample"         : 0.8,
    "colsample_bytree"  : 0.8,
    "min_child_weight"  : 5,
    "gamma"             : 0.1,
    "reg_alpha"         : 0.1,    # L1
    "reg_lambda"        : 1.0,    # L2
    "eval_metric"       : "logloss",
    "early_stopping_rounds": 30,
    "random_state"      : 42,
    "verbosity"         : 1,
}

# ==================================================
# GPU DETECTION
# ==================================================
def get_device():
    """
    Try CUDA first (XGBoost >= 2.0).
    Fall back to CPU if no GPU is available.
    """
    try:
        test_model = xgb.XGBClassifier(device="cuda", n_estimators=1)
        test_model.fit(
            np.array([[1, 2]]), np.array([0]),
            eval_set=[(np.array([[1, 2]]), np.array([0]))],
            verbose=False,
        )
        print("GPU detected — training on CUDA")
        return "cuda"
    except Exception as e:
        print(f"GPU not available ({e}), falling back to CPU")
        return "cpu"

# ==================================================
# LOAD DATA
# ==================================================
def load_data(path, split_name):
    print(f"\nLoading {split_name}: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run extract_features.py first.")

    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.strip()

    print(f"  Shape       : {df.shape}")
    print(f"  Columns     : {list(df.columns)}")

    # Verify label column exists
    if LABEL_COL not in df.columns:
        raise ValueError(f"'{LABEL_COL}' column missing from {path}")

    # Check which feature columns are present
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"  WARNING: missing features (will be filled with 0): {missing}")
        for c in missing:
            df[c] = 0

    # Label distribution
    label_counts = df[LABEL_COL].value_counts()
    print(f"  Label distribution:\n{label_counts.to_string()}")

    return df

# ==================================================
# FEATURE / LABEL SPLIT
# ==================================================
def prepare_xy(df):
    # Drop non-feature columns
    drop_cols = [URL_COL, LABEL_COL, TYPE_COL]
    drop_cols = [c for c in drop_cols if c in df.columns]

    X = df[FEATURE_COLS].copy()
    y = df[LABEL_COL].astype(int).values

    # Fill any remaining NaNs
    X = X.fillna(0)

    return X, y

# ==================================================
# THRESHOLD TUNING
# ==================================================
def find_best_threshold(model, X_val, y_val):
    """
    Find the threshold that maximises F1 on the validation/test set.
    Default 0.5 is almost always wrong — this is the single most
    impactful thing you can do for recall.
    """
    probs = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, probs)

    # F1 at each threshold
    f1_scores = np.where(
        (precisions + recalls) == 0, 0,
        2 * precisions * recalls / (precisions + recalls)
    )

    best_idx   = f1_scores.argmax()
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1     = f1_scores[best_idx]

    print(f"\nThreshold tuning:")
    print(f"  Default (0.50) F1 : {f1_score(y_val, (probs >= 0.50).astype(int)):.4f}")
    print(f"  Best threshold    : {best_thresh:.4f}")
    print(f"  Best F1           : {best_f1:.4f}")

    return best_thresh, probs

# ==================================================
# EVALUATION
# ==================================================
def evaluate(y_true, y_pred, probs, split_name, threshold):
    print(f"\n{'='*60}")
    print(f"EVALUATION — {split_name}  (threshold={threshold:.4f})")
    print(f"{'='*60}")

    report = classification_report(y_true, y_pred,
                                   target_names=["Legitimate", "Phishing"],
                                   digits=4)
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"Confusion matrix:")
    print(f"  TN={tn:,}  FP={fp:,}")
    print(f"  FN={fn:,}  TP={tp:,}")

    auc = roc_auc_score(y_true, probs)
    print(f"\nROC-AUC : {auc:.4f}")

    return report, cm, auc

# ==================================================
# MAIN
# ==================================================
def main():
    start = time.time()

    # ── Load ──────────────────────────────────────────────────────────────────
    df_train = load_data(TRAIN_FILE, "train")
    df_test  = load_data(TEST_FILE,  "test")

    X_train, y_train = prepare_xy(df_train)
    X_test,  y_test  = prepare_xy(df_test)

    print(f"\nFeature matrix shapes:")
    print(f"  X_train : {X_train.shape}   positives: {y_train.sum():,} / {len(y_train):,}")
    print(f"  X_test  : {X_test.shape}   positives: {y_test.sum():,} / {len(y_test):,}")

    # ── Class imbalance weight ─────────────────────────────────────────────────
    # If your dataset is 50/50 this will be 1.0 — no effect.
    # If phishing is a minority class this corrects for it automatically.
    n_neg  = (y_train == 0).sum()
    n_pos  = (y_train == 1).sum()
    scale  = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"\nscale_pos_weight: {scale:.4f}  (neg={n_neg:,} / pos={n_pos:,})")

    # ── GPU detection ──────────────────────────────────────────────────────────
    device = get_device()

    # ── Validation split (from train only — test set never touched here) ─────────
    # 80% train / 20% validation — stratified to keep class ratio identical
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size    = 0.20,
        random_state = 42,
        stratify     = y_train,   # preserve phishing ratio in both halves
    )
    print(f"\nTrain/val split:")
    print(f"  X_tr  : {X_tr.shape}   positives: {y_tr.sum():,}")
    print(f"  X_val : {X_val.shape}   positives: {y_val.sum():,}")

    # ── Build model ───────────────────────────────────────────────────────────
    model = xgb.XGBClassifier(
        **PARAMS,
        device            = device,
        scale_pos_weight  = scale,
        use_label_encoder = False,
    )

    # ── Train ──────────────────────────────────────────────────────────────────
    print(f"\nTraining XGBoost on {device.upper()}...")
    print(f"  n_estimators      : {PARAMS['n_estimators']}")
    print(f"  learning_rate     : {PARAMS['learning_rate']}")
    print(f"  max_depth         : {PARAMS['max_depth']}")
    print(f"  early_stopping    : {PARAMS['early_stopping_rounds']} rounds")
    print(f"  early stopping watches VAL set (NOT test set)\n")

    model.fit(
        X_tr, y_tr,
        eval_set        = [(X_val, y_val)],   # ✅ validation only — test is untouched
        verbose         = 50,
    )

    best_iter = model.best_iteration
    print(f"\nBest iteration: {best_iter}")

    # ── Threshold tuning (on validation set — test set never touched) ──────────
    best_threshold, _ = find_best_threshold(model, X_val, y_val)
    test_probs = model.predict_proba(X_test)[:, 1]

    # ── Evaluate at default threshold ─────────────────────────────────────────
    y_pred_default = (test_probs >= 0.50).astype(int)
    evaluate(y_test, y_pred_default, test_probs,
             "TEST SET — default threshold 0.50", 0.50)

    # ── Evaluate at best threshold ────────────────────────────────────────────
    y_pred_best = (test_probs >= best_threshold).astype(int)
    report, cm, auc = evaluate(y_test, y_pred_best, test_probs,
                               "TEST SET — tuned threshold", best_threshold)

    # ── Also check train set (to confirm no collapse) ─────────────────────────
    train_probs    = model.predict_proba(X_tr)[:, 1]
    y_pred_train   = (train_probs >= best_threshold).astype(int)
    train_f1       = f1_score(y_tr, y_pred_train)
    test_f1        = f1_score(y_test,  y_pred_best)

    print(f"\nOverfitting check:")
    print(f"  Train F1 : {train_f1:.4f}")
    print(f"  Test  F1 : {test_f1:.4f}")
    gap = train_f1 - test_f1
    if gap > 0.10:
        print(f"  WARNING: gap={gap:.4f} — model may still be overfitting")
    else:
        print(f"  Gap={gap:.4f} — looks healthy")

    # ── Feature importance ────────────────────────────────────────────────────
    print(f"\nTop 15 features by importance:")
    importance = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLS
    ).sort_values(ascending=False)

    for feat, score in importance.head(15).items():
        bar = "█" * int(score * 400)
        print(f"  {feat:<35} {score:.4f}  {bar}")

    # Sanity check: if any removed leaky feature somehow crept back in,
    # you'd see keyword_score / brand_similarity / suspicious_tld near the top
    importance.to_csv("feature_importance.csv", header=["importance"])

    # ── Save model ────────────────────────────────────────────────────────────
    # model.save_model(MODEL_FILE)
    # print(f"\nModel saved → {MODEL_FILE}")

    # ── Save eval report ──────────────────────────────────────────────────────
    with open(REPORT_FILE, "w") as fh:
        fh.write(f"Best threshold : {best_threshold:.4f}\n")
        fh.write(f"ROC-AUC        : {auc:.4f}\n")
        fh.write(f"Train F1       : {train_f1:.4f}\n")
        fh.write(f"Test  F1       : {test_f1:.4f}\n\n")
        fh.write(report)
        tn, fp, fn, tp = cm.ravel()
        fh.write(f"\nConfusion matrix (tuned threshold):\n")
        fh.write(f"  TN={tn}  FP={fp}\n  FN={fn}  TP={tp}\n")

    print(f"Report saved  → {REPORT_FILE}")

    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed/60:.1f} minutes")
    print("="*60)


# ==================================================
# INFERENCE HELPER (reuse trained model on new URLs)
# ==================================================
def predict_urls(urls: list, model_path=MODEL_FILE, threshold=None):
    """
    Convenience function — load model and predict on a list of raw URLs.

    Usage:
        from train_model import predict_urls
        results = predict_urls(["http://paypal-login.xyz/secure", "https://google.com"])
        print(results)
    """
    import sys, importlib.util

    # Load feature extractor
    spec = importlib.util.spec_from_file_location(
        "extract_features", "extract_features.py")
    ef = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ef)

    # Extract features
    rows = [ef.extract_features(url) for url in urls]
    X    = pd.DataFrame(rows)[FEATURE_COLS].fillna(0)

    # Load model
    model = xgb.XGBClassifier()
    model.load_model(model_path)

    # Load saved threshold from report if not provided
    if threshold is None:
        threshold = 0.5
        if os.path.exists(REPORT_FILE):
            with open(REPORT_FILE) as fh:
                for line in fh:
                    if line.startswith("Best threshold"):
                        threshold = float(line.split(":")[1].strip())
                        break

    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    return pd.DataFrame({
        "url"       : urls,
        "prob"      : probs.round(4),
        "prediction": ["Phishing" if p else "Legitimate" for p in preds],
    })


if __name__ == "__main__":
    main()