from sklearn.metrics import roc_auc_score, accuracy_score

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict_proba(X_test)
    auc = roc_auc_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred > 0.5)
    return {'auc': auc, 'accuracy': acc}
