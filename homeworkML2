import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r'C:\Users\Пользователь\Downloads\AmesHousing.csv')

df_clean = df.copy()

cat_cols_none = ['Alley', 'Pool QC', 'Fence']
for col in cat_cols_none:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].fillna('None')

num_cols_zero = ['Bsmt Full Bath', 'Garage Area']
for col in num_cols_zero:
    if col in df_clean.columns:
        df_clean[col] = df_clean[col].fillna(0)

df_clean['Lot Frontage'] = df_clean.groupby('Neighborhood')['Lot Frontage'].transform(
    lambda x: x.fillna(x.median())
)

numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

categorical_cols = df_clean.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'None')


print(df_clean.isnull().sum().sum())



df_clean['Age_at_Sale'] = df_clean['Yr Sold'] - df_clean['Year Built']
df_clean['Years_Since_Remodel'] = df_clean['Yr Sold'] - df_clean['Year Remod/Add']
df_clean['Age_at_Sale'] = df_clean['Age_at_Sale'].clip(lower=0)
df_clean['Years_Since_Remodel'] = df_clean['Years_Since_Remodel'].clip(lower=0)

categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()

if 'Id' in df_clean.columns:
    df_clean = df_clean.drop('Id', axis=1)

df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)

X = df_encoded.drop('SalePrice', axis=1)
y = df_encoded['SalePrice']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)

y_pred = ridge.predict(X_test_scaled)
print(f"\nRidge R² score: {r2_score(y_test, y_pred):.4f}")
print(f"Ridge RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'coefficient': ridge.coef_
})
feature_importance['abs_coef'] = np.abs(feature_importance['coefficient'])
top_10_features = feature_importance.nlargest(10, 'abs_coef')

print("\nТоп-10 самых важных признаков по модулю коэффициента:")
print(top_10_features[['feature', 'coefficient']].to_string(index=False))


plt.figure(figsize=(12, 6))
colors = ['red' if c < 0 else 'green' for c in top_10_features['coefficient']]
plt.barh(range(len(top_10_features)), top_10_features['coefficient'], color=colors)
plt.yticks(range(len(top_10_features)), top_10_features['feature'])
plt.xlabel('Коэффициент')
plt.title('Топ-10 важных признаков (Ridge регрессия)')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].scatter(df_clean['Gr Liv Area'], df_clean['SalePrice'], alpha=0.5, edgecolors='black', linewidth=0.5)
axes[0, 0].set_xlabel('Жилая площадь (Gr Liv Area)')
axes[0, 0].set_ylabel('Цена продажи')
axes[0, 0].set_title('Цена vs Жилая площадь (до удаления аномалий)')

z_scores_price = np.abs((df_clean['SalePrice'] - df_clean['SalePrice'].mean()) / df_clean['SalePrice'].std())
z_scores_area = np.abs((df_clean['Gr Liv Area'] - df_clean['Gr Liv Area'].mean()) / df_clean['Gr Liv Area'].std())
anomalies_zscore = (z_scores_price > 3) | (z_scores_area > 3)

Q1_price = df_clean['SalePrice'].quantile(0.25)
Q3_price = df_clean['SalePrice'].quantile(0.75)
IQR_price = Q3_price - Q1_price
anomalies_iqr_price = (df_clean['SalePrice'] < (Q1_price - 1.5 * IQR_price)) | \
                       (df_clean['SalePrice'] > (Q3_price + 1.5 * IQR_price))

Q1_area = df_clean['Gr Liv Area'].quantile(0.25)
Q3_area = df_clean['Gr Liv Area'].quantile(0.75)
IQR_area = Q3_area - Q1_area
anomalies_iqr_area = (df_clean['Gr Liv Area'] < (Q1_area - 1.5 * IQR_area)) | \
                      (df_clean['Gr Liv Area'] > (Q3_area + 1.5 * IQR_area))

anomalies_iqr = anomalies_iqr_price | anomalies_iqr_area

iso_forest = IsolationForest(contamination=0.05, random_state=42)
anomalies_if = iso_forest.fit_predict(df_clean[['Gr Liv Area', 'SalePrice']]) == -1

anomalies_combined = (anomalies_zscore.astype(int) + anomalies_iqr.astype(int) + anomalies_if.astype(int)) >= 2

print(f"\nАномалии по Z-score: {anomalies_zscore.sum()}")
print(f"Аномалии по IQR: {anomalies_iqr.sum()}")
print(f"Аномалии по Isolation Forest: {anomalies_if.sum()}")
print(f"Комбинированные аномалии: {anomalies_combined.sum()}")

axes[0, 1].scatter(df_clean['Gr Liv Area'], df_clean['SalePrice'], alpha=0.5, edgecolors='black', linewidth=0.5)
axes[0, 1].scatter(df_clean[anomalies_combined]['Gr Liv Area'], 
                   df_clean[anomalies_combined]['SalePrice'], 
                   color='red', s=50, label='Аномалии', edgecolors='black')
axes[0, 1].set_xlabel('Жилая площадь (Gr Liv Area)')
axes[0, 1].set_ylabel('Цена продажи')
axes[0, 1].set_title('Выявленные аномалии')
axes[0, 1].legend()

df_clean['Price_per_SqFt'] = df_clean['SalePrice'] / df_clean['Gr Liv Area']
very_cheap = df_clean[df_clean['Gr Liv Area'] > df_clean['Gr Liv Area'].median()]
suspicious = very_cheap[very_cheap['Price_per_SqFt'] < very_cheap['Price_per_SqFt'].quantile(0.05)]
print(f"\nПодозрительно дешевые дома (большая площадь, низкая цена за кв.фут): {len(suspicious)}")

df_no_anomalies = df_clean[~anomalies_combined].copy()


def train_ridge_model(data):
    data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)
    X = data_encoded.drop(['SalePrice', 'Price_per_SqFt'], axis=1, errors='ignore')
    y = data_encoded['SalePrice']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)
    y_pred = ridge.predict(X_test_scaled)
    
    return {
        'R²': r2_score(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred)
    }

print("\n=== СРАВНЕНИЕ КАЧЕСТВА РЕГРЕССИИ ===")
print("ДО удаления аномалий:")
results_before = train_ridge_model(df_clean)
for metric, value in results_before.items():
    print(f"  {metric}: {value:.4f}")

print("\nПОСЛЕ удаления аномалий:")
results_after = train_ridge_model(df_no_anomalies)
for metric, value in results_after.items():
    print(f"  {metric}: {value:.4f}")

axes[1, 0].scatter(df_clean['Gr Liv Area'], df_clean['SalePrice'], alpha=0.3, label='До', color='blue')
axes[1, 0].scatter(df_no_anomalies['Gr Liv Area'], df_no_anomalies['SalePrice'], alpha=0.3, label='После', color='green')
axes[1, 0].set_xlabel('Жилая площадь (Gr Liv Area)')
axes[1, 0].set_ylabel('Цена продажи')
axes[1, 0].set_title('Сравнение данных до и после удаления аномалий')
axes[1, 0].legend()

metrics = ['R²', 'RMSE', 'MAE']
before_values = [results_before['R²'], results_before['RMSE'], results_before['MAE']]
after_values = [results_after['R²'], results_after['RMSE'], results_after['MAE']]

x = np.arange(len(metrics))
width = 0.35

axes[1, 1].bar(x - width/2, before_values, width, label='До удаления', alpha=0.7)
axes[1, 1].bar(x + width/2, after_values, width, label='После удаления', alpha=0.7)
axes[1, 1].set_xlabel('Метрики')
axes[1, 1].set_ylabel('Значения')
axes[1, 1].set_title('Сравнение метрик качества модели')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(metrics)
axes[1, 1].legend()

plt.tight_layout()
plt.show()

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

cluster_features = ['Gr Liv Area', 'Overall Qual', 'Total Bsmt SF', 'Garage Area', 
                    'Year Built', 'Full Bath', 'Bedroom AbvGr', 'Lot Area']

scaler = StandardScaler()
X_cluster = scaler.fit_transform(df_clean[cluster_features])

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df_clean['Segment'] = kmeans.fit_predict(X_cluster)

print("\n=== СЕГМЕНТАЦИЯ ОБЪЕКТОВ ===")
print("\nХарактеристики сегментов:")
segment_stats = df_clean.groupby('Segment')[cluster_features].mean()
print(segment_stats)

print(f"\nРазмер сегментов:")
print(df_clean['Segment'].value_counts().sort_index())

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

scatter = axes[0, 0].scatter(df_clean['Gr Liv Area'], df_clean['Overall Qual'], 
                             c=df_clean['Segment'], cmap='viridis', alpha=0.6)
axes[0, 0].set_xlabel('Жилая площадь')
axes[0, 0].set_ylabel('Общее качество')
axes[0, 0].set_title('Сегменты: Площадь vs Качество')
plt.colorbar(scatter, ax=axes[0, 0], label='Сегмент')

scatter = axes[0, 1].scatter(df_clean['Gr Liv Area'], df_clean['Year Built'], 
                             c=df_clean['Segment'], cmap='viridis', alpha=0.6)
axes[0, 1].set_xlabel('Жилая площадь')
axes[0, 1].set_ylabel('Год постройки')
axes[0, 1].set_title('Сегменты: Площадь vs Год постройки')
plt.colorbar(scatter, ax=axes[0, 1], label='Сегмент')

df_clean.boxplot(column='SalePrice', by='Segment', ax=axes[1, 0])
axes[1, 0].set_title('Распределение цен по сегментам')
axes[1, 0].set_xlabel('Сегмент')
axes[1, 0].set_ylabel('Цена продажи')

df_clean['Segment'].value_counts().sort_index().plot(kind='bar', ax=axes[1, 1], color='skyblue')
axes[1, 1].set_title('Количество объектов в сегментах')
axes[1, 1].set_xlabel('Сегмент')
axes[1, 1].set_ylabel('Количество')

plt.tight_layout()
plt.show()

pca_features = df_clean.select_dtypes(include=[np.number]).columns
pca_features = [col for col in pca_features if col not in ['SalePrice', 'Segment', 'Price_per_SqFt']]

X_pca = StandardScaler().fit_transform(df_clean[pca_features])

pca = PCA()
X_pca_transformed = pca.fit_transform(X_pca)

cumulative_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
n_components_95 = np.argmax(cumulative_variance_ratio >= 0.95) + 1

print(f"\n=== PCA АНАЛИЗ ===")
print(f"Количество компонент для 95% дисперсии: {n_components_95}")
print(f"Объясненная дисперсия с {n_components_95} компонентами: {cumulative_variance_ratio[n_components_95-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, 'b-')
axes[0].axhline(y=0.95, color='r', linestyle='--', label='95% дисперсии')
axes[0].axvline(x=n_components_95, color='r', linestyle='--')
axes[0].set_xlabel('Количество компонент')
axes[0].set_ylabel('Кумулятивная объясненная дисперсия')
axes[0].set_title('Объясненная дисперсия PCA')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_pca)

scatter = axes[1].scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], 
                         c=df_clean['SalePrice'], cmap='viridis', alpha=0.5)
axes[1].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} variance)')
axes[1].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} variance)')
axes[1].set_title('PCA: Первые две компоненты')
plt.colorbar(scatter, ax=axes[1], label='Цена продажи')

plt.tight_layout()
plt.show()

pca_final = PCA(n_components=n_components_95)
X_pca_final = pca_final.fit_transform(X_pca)

X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
    X_pca_final, df_clean['SalePrice'], test_size=0.2, random_state=42
)

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

models_pca = {
    'Ridge': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

print("\n=== МОДЕЛИ НА PCA КОМПОНЕНТАХ ===")
for name, model in models_pca.items():
    model.fit(X_train_pca, y_train_pca)
    y_pred_pca = model.predict(X_test_pca)
    r2 = r2_score(y_test_pca, y_pred_pca)
    rmse = np.sqrt(mean_squared_error(y_test_pca, y_pred_pca))
    print(f"{name}: R² = {r2:.4f}, RMSE = {rmse:.2f}")

print("\n=== АНАЛИЗ ДИНАМИКИ ЦЕН И СЕЗОННОСТИ ===")

yearly_prices = df_clean.groupby('Yr Sold')['SalePrice'].agg(['mean', 'median', 'count'])
print("\nДинамика цен по годам:")
print(yearly_prices)

monthly_prices = df_clean.groupby('Mo Sold')['SalePrice'].agg(['mean', 'median', 'count'])
print("\nДинамика цен по месяцам:")
print(monthly_prices)

df_clean['Season'] = pd.cut(df_clean['Mo Sold'], 
                            bins=[0, 2, 5, 8, 11, 12], 
                            labels=['Зима', 'Весна', 'Лето', 'Осень', 'Зима_end'])
seasonal_prices = df_clean.groupby('Season')['SalePrice'].agg(['mean', 'median', 'std', 'count'])
print("\nЦены по сезонам:")
print(seasonal_prices)

crisis_analysis = df_clean.groupby(['Yr Sold', 'Mo Sold'])['SalePrice'].agg(['mean', 'median', 'count']).unstack()
print("\nДетальная динамика цен (год-месяц):")
print(crisis_analysis)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

axes[0, 0].plot(yearly_prices.index, yearly_prices['mean'], marker='o', linewidth=2, markersize=10, label='Средняя цена')
axes[0, 0].plot(yearly_prices.index, yearly_prices['median'], marker='s', linewidth=2, markersize=10, label='Медианная цена')
axes[0, 0].fill_between(yearly_prices.index, 
                        yearly_prices['mean'] - df_clean.groupby('Yr Sold')['SalePrice'].std(),
                        yearly_prices['mean'] + df_clean.groupby('Yr Sold')['SalePrice'].std(),
                        alpha=0.3)
axes[0, 0].set_xlabel('Год')
axes[0, 0].set_ylabel('Цена продажи ($)')
axes[0, 0].set_title('Динамика цен по годам (2006-2010)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axvspan(2008, 2009, alpha=0.2, color='red', label='Кризис 2008')
axes[0, 0].legend()

months_names = ['Янв', 'Фев', 'Мар', 'Апр', 'Май', 'Июн', 'Июл', 'Авг', 'Сен', 'Окт', 'Ноя', 'Дек']
axes[0, 1].bar(monthly_prices.index, monthly_prices['mean'], color='steelblue', alpha=0.7)
axes[0, 1].set_xlabel('Месяц')
axes[0, 1].set_ylabel('Средняя цена продажи ($)')
axes[0, 1].set_title('Сезонность цен по месяцам')
axes[0, 1].set_xticks(range(1, 13))
axes[0, 1].set_xticklabels(months_names)
axes[0, 1].grid(True, alpha=0.3, axis='y')

axes[1, 0].bar(monthly_prices.index, monthly_prices['count'], color='coral', alpha=0.7)
axes[1, 0].set_xlabel('Месяц')
axes[1, 0].set_ylabel('Количество продаж')
axes[1, 0].set_title('Количество продаж по месяцам')
axes[1, 0].set_xticks(range(1, 13))
axes[1, 0].set_xticklabels(months_names)
axes[1, 0].grid(True, alpha=0.3, axis='y')

seasons_compare = df_clean[df_clean['Season'].isin(['Весна', 'Зима', 'Лето', 'Осень'])]
bp = axes[1, 1].boxplot([seasons_compare[seasons_compare['Season'] == 'Весна']['SalePrice'],
                         seasons_compare[seasons_compare['Season'] == 'Лето']['SalePrice'],
                         seasons_compare[seasons_compare['Season'] == 'Осень']['SalePrice'],
                         seasons_compare[seasons_compare['Season'] == 'Зима']['SalePrice']],
                        labels=['Весна', 'Лето', 'Осень', 'Зима'])
axes[1, 1].set_title('Распределение цен по сезонам')
axes[1, 1].set_ylabel('Цена продажи ($)')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

print("\n=== АНАЛИЗ КРИЗИСА 2008 ===")

pre_crisis = df_clean[df_clean['Yr Sold'].isin([2006, 2007])]['SalePrice']
during_crisis = df_clean[df_clean['Yr Sold'] == 2008]['SalePrice']
post_crisis = df_clean[df_clean['Yr Sold'].isin([2009, 2010])]['SalePrice']

print(f"Средняя цена до кризиса (2006-2007): ${pre_crisis.mean():,.0f}")
print(f"Средняя цена во время кризиса (2008): ${during_crisis.mean():,.0f}")
print(f"Средняя цена после кризиса (2009-2010): ${post_crisis.mean():,.0f}")
print(f"Падение цен в 2008 vs до кризиса: {((pre_crisis.mean() - during_crisis.mean()) / pre_crisis.mean() * 100):.1f}%")

spring_prices = df_clean[df_clean['Season'] == 'Весна']['SalePrice']
winter_prices = df_clean[df_clean['Season'] == 'Зима']['SalePrice']
summer_prices = df_clean[df_clean['Season'] == 'Лето']['SalePrice']
fall_prices = df_clean[df_clean['Season'] == 'Осень']['SalePrice']

print(f"\nСредняя цена весной: ${spring_prices.mean():,.0f}")
print(f"Средняя цена зимой: ${winter_prices.mean():,.0f}")
print(f"Разница весна-зима: ${spring_prices.mean() - winter_prices.mean():,.0f} ({(spring_prices.mean()/winter_prices.mean() - 1)*100:.1f}%)")
print(f"Средняя цена летом: ${summer_prices.mean():,.0f}")
print(f"Средняя цена осенью: ${fall_prices.mean():,.0f}")

pivot_prices = df_clean.pivot_table(values='SalePrice', index='Yr Sold', columns='Mo Sold', aggfunc='mean')

plt.figure(figsize=(14, 6))
sns.heatmap(pivot_prices, annot=True, fmt='.0f', cmap='YlOrRd', 
            xticklabels=months_names, cbar_kws={'label': 'Средняя цена ($)'})
plt.title('Тепловая карта цен: Год vs Месяц')
plt.xlabel('Месяц')
plt.ylabel('Год')
plt.tight_layout()
plt.show()

print("\n=== АНАЛИЗ ВОЗРАСТА ДОМА ===")
df_clean['Age_Group'] = pd.cut(df_clean['Age_at_Sale'], 
                                bins=[0, 10, 20, 50, 100, 200], 
                                labels=['0-10 лет', '10-20 лет', '20-50 лет', '50-100 лет', '100+ лет'])

age_analysis = df_clean.groupby('Age_Group')['SalePrice'].agg(['mean', 'median', 'count'])
print("\nЦены по возрастным группам:")
print(age_analysis)

print(f"\nСредний возраст дома на момент продажи: {df_clean['Age_at_Sale'].mean():.1f} лет")
print(f"Среднее время с последнего ремонта: {df_clean['Years_Since_Remodel'].mean():.1f} лет")
print(f"Максимальный возраст дома: {df_clean['Age_at_Sale'].max():.0f} лет")

print("\n" + "="*60)
print("ИТОГОВАЯ СВОДКА АНАЛИЗА")
print("="*60)
print(f"1. Лучшая модель Ridge показала R² = {results_after['R²']:.4f} после удаления аномалий")
print(f"2. Выявлено {anomalies_combined.sum()} аномальных объектов")
print(f"3. Кризис 2008 года привел к падению цен на {((pre_crisis.mean() - during_crisis.mean()) / pre_crisis.mean() * 100):.1f}%")
print(f"4. Весной цены выше чем зимой на {((spring_prices.mean()/winter_prices.mean() - 1)*100):.1f}%")
print(f"5. PCA с {n_components_95} компонентами объясняет 95% дисперсии")