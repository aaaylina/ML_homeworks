import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import *

import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r"C:\Users\Пользователь\Downloads\heart.csv")
print(f"Размер: {df.shape}, пропуски:\n{df.isnull().sum()}\n")
print(f"Распределение классов:\n{df['target'].value_counts()}\n")

X = df.drop('target', axis=1)
y = df['target']

scaler = RobustScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")


def evaluate(model, X_tr, X_te, y_tr, y_te, name):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    
    print(f"\n--- {name} ---")
    print(classification_report(y_te, y_pred, target_names=['No Disease', 'Disease']))
    print(f"ROC-AUC: {roc_auc_score(y_te, y_prob):.4f}")
    
    cm = confusion_matrix(y_te, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('Actual'); plt.xlabel('Predicted'); plt.show()
    
    return {'Accuracy': accuracy_score(y_te, y_pred),
            'Precision': precision_score(y_te, y_pred, zero_division=0),
            'Recall': recall_score(y_te, y_pred, zero_division=0),
            'F1': f1_score(y_te, y_pred, zero_division=0),
            'ROC_AUC': roc_auc_score(y_te, y_prob)}

# ---------------------------
# 3. Модели по умолчанию
# ---------------------------
print("\n========== МОДЕЛИ ПО УМОЛЧАНИЮ ==========")
results_default = {}
models_def = {
    'LogisticRegression': LogisticRegression(max_iter=5000, random_state=42),
    'SVC_linear': SVC(kernel='linear', probability=True, random_state=42),
    'SVC_rbf': SVC(kernel='rbf', probability=True, random_state=42),
    'DecisionTree': DecisionTreeClassifier(random_state=42)
}
for name, model in models_def.items():
    results_default[name] = evaluate(model, X_train, X_test, y_train, y_test, name)

print("\nСводка (Default):")
print(pd.DataFrame(results_default).T.round(4))

# ---------------------------
# 4. GridSearchCV
# ---------------------------
print("\n========== ПОИСК ГИПЕРПАРАМЕТРОВ ==========")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# LogisticRegression
grid_lr = GridSearchCV(LogisticRegression(max_iter=5000, random_state=42),
    {'C': [0.01, 0.1, 1, 10], 'penalty': ['l1', 'l2'], 'solver': ['liblinear', 'saga']},
    cv=cv, scoring='roc_auc', n_jobs=-1)
grid_lr.fit(X_train, y_train)
print(f"LR best: {grid_lr.best_params_} | CV AUC: {grid_lr.best_score_:.4f}")
best_lr = grid_lr.best_estimator_

# SVC
grid_svc = GridSearchCV(SVC(probability=True, random_state=42),
    {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.01, 0.1], 'kernel': ['rbf', 'poly']},
    cv=cv, scoring='roc_auc', n_jobs=-1)
grid_svc.fit(X_train, y_train)
print(f"SVC best: {grid_svc.best_params_} | CV AUC: {grid_svc.best_score_:.4f}")
best_svc = grid_svc.best_estimator_

# DecisionTree
grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42),
    {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10], 'criterion': ['gini', 'entropy']},
    cv=cv, scoring='roc_auc', n_jobs=-1)
grid_dt.fit(X_train, y_train)
print(f"DT best: {grid_dt.best_params_} | CV AUC: {grid_dt.best_score_:.4f}")
best_dt = grid_dt.best_estimator_

# ---------------------------
# 5. Оценка лучших моделей
# ---------------------------
print("\n========== ЛУЧШИЕ МОДЕЛИ НА ТЕСТЕ ==========")
results_tuned = {}
for name, model in zip(['LogisticRegression', 'SVC', 'DecisionTree'], [best_lr, best_svc, best_dt]):
    results_tuned[name] = evaluate(model, X_train, X_test, y_train, y_test, name + ' Tuned')

print("\nСводка (Tuned):")
print(pd.DataFrame(results_tuned).T.round(4))

# ---------------------------
# 6. Интерпретация
# ---------------------------
# 6.1 Коэффициенты LR
coef = pd.DataFrame({'feature': X.columns, 'coef': best_lr.coef_[0]})
coef['abs'] = np.abs(coef['coef'])
top10 = coef.nlargest(10, 'abs')

plt.figure(figsize=(10,5))
colors = ['red' if c < 0 else 'green' for c in top10['coef']]
plt.barh(top10['feature'][::-1], top10['abs'][::-1], color=colors[::-1])
plt.title('Топ-10 признаков по |коэффициенту| (LogisticRegression)')
plt.xlabel('|Коэффициент|'); plt.tight_layout(); plt.show()
print("\nТоп-10 LR:\n", top10[['feature', 'coef']].to_string(index=False))

# 6.2 Дерево
plt.figure(figsize=(20,10))
plot_tree(best_dt, feature_names=X.columns, class_names=['No', 'Disease'],
          filled=True, rounded=True, max_depth=4, fontsize=9)
plt.title('Decision Tree (depth ≤ 4)'); plt.tight_layout(); plt.show()

root_f = X.columns[best_dt.tree_.feature[0]]
print(f"\nКорень дерева: {root_f}")
print(f"Позиция в топе LR: {coef[coef['feature']==root_f].index[0]+1}")
if root_f in top10['feature'].values:
    print("✓ Корень в топ-10 LR — модели согласованы")
else:
    print("! Корень НЕ в топ-10 LR")

# 6.3 Веса SVM (linear)
svm_lin = SVC(kernel='linear', C=1, probability=True, random_state=42)
svm_lin.fit(X_train, y_train)
svm_w = pd.DataFrame({'feature': X.columns, 'weight': svm_lin.coef_[0]})
svm_w['abs'] = np.abs(svm_w['weight'])
svm_w = svm_w.nlargest(10, 'abs')

plt.figure(figsize=(10,5))
colors_s = ['red' if w < 0 else 'green' for w in svm_w['weight']]
plt.barh(svm_w['feature'][::-1], svm_w['abs'][::-1], color=colors_s[::-1])
plt.title('Топ-10 признаков SVM (linear)'); plt.xlabel('|Вес|')
plt.tight_layout(); plt.show()

# ---------------------------
# 7. ROC-кривые
# ---------------------------
plt.figure(figsize=(8,6))
for name, model in zip(['LR', 'SVM', 'DT'], [best_lr, best_svc, best_dt]):
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:,1])
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC={roc_auc_score(y_test, model.predict_proba(X_test)[:,1]):.3f})')
plt.plot([0,1], [0,1], 'k--', lw=1)
plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC-кривые')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

print("\n========== ГОТОВО ==========")