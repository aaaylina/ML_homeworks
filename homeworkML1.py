import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========== 1. ЗАГРУЗКА ДАННЫХ ==========
df = pd.read_csv(r'C:\Users\Пользователь\Downloads\data.csv')

if df.iloc[0, 0] == 'x1' or isinstance(df.iloc[0, 0], str):
    data = df.iloc[1:].values.astype(float)
else:
    data = df.values.astype(float)

print(f"Размер данных: {data.shape[0]} объектов, {data.shape[1]} признаков")

# ========== 2. НОРМАЛИЗАЦИЯ ==========
def normalize(X):
    min_vals = X.min(axis=0)
    max_vals = X.max(axis=0)
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1
    return (X - min_vals) / range_vals

data_norm = normalize(data)

# ========== 3. РУЧНОЙ K-MEANS ==========
def kmeans_manual(X, k, max_iters=100, tol=1e-4, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples, n_features = X.shape
    idx = np.random.choice(n_samples, k, replace=False)
    centroids = X[idx].copy()
    
    labels = np.zeros(n_samples, dtype=int)
    inertia_history = []
    
    for iteration in range(max_iters):
        distances = np.zeros((n_samples, k))
        for j in range(k):
            distances[:, j] = np.sqrt(np.sum((X - centroids[j]) ** 2, axis=1))
        
        new_labels = np.argmin(distances, axis=1)
        
        new_centroids = np.zeros((k, n_features))
        for j in range(k):
            cluster_points = X[new_labels == j]
            if len(cluster_points) > 0:
                new_centroids[j] = cluster_points.mean(axis=0)
            else:
                new_centroids[j] = X[np.random.choice(n_samples)]
        
        inertia = 0
        for j in range(k):
            cluster_points = X[new_labels == j]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - new_centroids[j]) ** 2)
        inertia_history.append(inertia)
        
        centroid_shift = np.sqrt(np.sum((new_centroids - centroids) ** 2))
        centroids = new_centroids
        labels = new_labels
        
        if centroid_shift < tol:
            print(f"  Сходимость на итерации {iteration + 1}")
            break
    
    return labels, centroids, inertia, inertia_history

# ========== 4. МЕТОД ЛОКТЯ ==========
def elbow_method(X, k_range=range(2, 11), n_init=10):
    inertias = []
    
    print("\n=== МЕТОД ЛОКТЯ ===")
    for k in k_range:
        best_inertia = float('inf')
        print(f"k = {k}: ", end="")
        
        for i in range(n_init):
            _, _, inertia, _ = kmeans_manual(X, k, max_iters=100, random_state=i)
            if inertia < best_inertia:
                best_inertia = inertia
        
        inertias.append(best_inertia)
        print(f"инерция = {best_inertia:.2f}")
    
    # График
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(list(k_range), inertias, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Количество кластеров k')
    plt.ylabel('Инерция')
    plt.title('Метод локтя')
    plt.grid(True, alpha=0.3)
    
    # Поиск локтя
    inertias_norm = (inertias - np.min(inertias)) / (np.max(inertias) - np.min(inertias))
    angles = []
    for i in range(1, len(k_range)-1):
        v1 = np.array([1, inertias_norm[i-1] - inertias_norm[i]])
        v2 = np.array([1, inertias_norm[i+1] - inertias_norm[i]])
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
        angle = np.arccos(np.clip(cos_angle, -1, 1))
        angles.append(angle)
    
    elbow_idx = np.argmax(angles) + 1
    optimal_k = list(k_range)[elbow_idx]
    
    plt.subplot(1, 2, 2)
    plt.plot(list(k_range)[1:-1], angles, 'ro-', linewidth=2, markersize=8)
    plt.xlabel('Количество кластеров k')
    plt.ylabel('Угол изгиба')
    plt.title('Определение локтя')
    plt.grid(True, alpha=0.3)
    plt.axvline(x=optimal_k, color='green', linestyle='--', label=f'k = {optimal_k}')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    return optimal_k

# ========== 5. ЗАПУСК ==========
optimal_k = elbow_method(data_norm, k_range=range(2, 11))
print(f"\nОптимальное k = {optimal_k}")

# Финальная кластеризация
best_labels, best_centroids, best_inertia, _ = kmeans_manual(data_norm, optimal_k, random_state=42)

print("\nРаспределение по кластерам:")
for label in range(optimal_k):
    count = np.sum(best_labels == label)
    print(f"  Кластер {label}: {count} точек ({100*count/len(best_labels):.1f}%)")

# ========== 6. ВИЗУАЛИЗАЦИЯ PCA ==========
X_c = data_norm - data_norm.mean(axis=0)
eig_vals, eig_vecs = np.linalg.eigh(np.cov(X_c.T))
idx = np.argsort(eig_vals)[::-1]
eig_vecs = eig_vecs[:, idx]
eig_vals = eig_vals[idx]

pca = X_c @ eig_vecs[:, :2]

# Поворачиваем на 90°: меняем X и Y местами, и инвертируем новый X
pca_x = -pca[:, 1]  # было Y, стало X с инверсией
pca_y = pca[:, 0]   # было X, стало Y

plt.figure(figsize=(10, 4))

plt.subplot(121)
plt.scatter(pca_x, pca_y, s=5, c='gray', alpha=0.5)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Исходные данные (PCA)')
plt.grid(True, alpha=0.3)

plt.subplot(122)
scatter = plt.scatter(pca_x, pca_y, s=5, c=best_labels, cmap='tab10', alpha=0.7)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title(f'K-means (k={optimal_k})')
plt.grid(True, alpha=0.3)
plt.colorbar(scatter, label='Кластер')

plt.tight_layout()
plt.show()

print(f"\nИнерция: {best_inertia:.2f}")