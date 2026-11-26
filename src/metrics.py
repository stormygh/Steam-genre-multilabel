import numpy as np
from sklearn.metrics import f1_score, hamming_loss, average_precision_score

def evaluate(Y_true, Y_proba, threshold=0.5):
    Y_true = np.asarray(Y_true)
    Y_proba = np.asarray(Y_proba)
    Y_pred = (Y_proba >= threshold).astype(int)
    return {
        "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
        "hamming": hamming_loss(Y_true, Y_pred),
        "pr_auc_macro": average_precision_score(Y_true, Y_proba, average="macro"),
    }

# так как f1 зависит от порога, а его подбираем только на 2 этапе, 
# то изначально вспомогательно смотрим на pr_auc_macro как общее качество ранжирования
