"""
K-Means Customer Segmentation — Simple & Clean
Dataset: Mall_Customers.csv from Kaggle
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ── STEP 1: LOAD DATA ──────────────────────────────
df = pd.read_csv('Mall_Customers.csv')
# If using the generated sample, replace above line with the block below:
# np.random.seed(42); n=200
# X_list=[]
# for cx,cy in [(25,80),(75,80),(50,50),(25,20),(75,20)]:
#     X_list.append(np.column_stack([np.random.normal(cx,8,n//5),np.random.normal(cy,8,n//5)]))
# df=pd.DataFrame(np.clip(np.vstack(X_list),1,99),columns=['Annual Income (k$)','Spending Score (1-100)'])
# df['Age']=np.random.randint(18,70,n); df['Genre']=np.random.choice(['Male','Female'],n)

print("Shape:", df.shape)
print(df.head())

# ── STEP 2: SELECT FEATURES & SCALE ───────────────
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── STEP 3: ELBOW METHOD (find best K) ────────────
inertias = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# ── STEP 4: SILHOUETTE SCORES ─────────────────────
sil_scores = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels))

# ── STEP 5: TRAIN FINAL MODEL (K=5) ───────────────
K = 5
kmeans = KMeans(n_clusters=K, init='k-means++', n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)
centroids = scaler.inverse_transform(kmeans.cluster_centers_)

# ── STEP 6: PRINT RESULTS ─────────────────────────
stats = df.groupby('Cluster').agg(
    Count=('Annual Income (k$)', 'count'),
    Avg_Income=('Annual Income (k$)', 'mean'),
    Avg_Spending=('Spending Score (1-100)', 'mean'),
    Avg_Age=('Age', 'mean')
).round(1)
print("\n=== Cluster Statistics ===")
print(stats)
print(f"\nSilhouette Score: {silhouette_score(X_scaled, df['Cluster']):.4f}")
print(f"Inertia: {kmeans.inertia_:.2f}")
print(f"Iterations to converge: {kmeans.n_iter_}")

# ── STEP 7: PLOT ALL 6 GRAPHS ─────────────────────
COLORS = ['#3266ad', '#d85a30', '#1d9e75', '#ba7517', '#993556']

fig = plt.figure(figsize=(18, 12))
fig.suptitle('K-Means Customer Segmentation', fontsize=16, fontweight='bold', y=0.98)

# Graph 1 — Elbow Curve
ax1 = fig.add_subplot(2, 3, 1)
ax1.plot(range(1, 11), inertias, 'o-', color='#3266ad', lw=2)
ax1.axvline(5, color='#d85a30', ls='--', alpha=0.8, label='K=5')
ax1.set_title('Elbow Method')
ax1.set_xlabel('K (clusters)')
ax1.set_ylabel('Inertia (WCSS)')
ax1.legend(); ax1.grid(alpha=0.3)

# Graph 2 — Silhouette Scores
ax2 = fig.add_subplot(2, 3, 2)
ax2.plot(range(2, 11), sil_scores, 's-', color='#1d9e75', lw=2)
ax2.axvline(5, color='#d85a30', ls='--', alpha=0.8, label='K=5')
ax2.set_title('Silhouette Scores')
ax2.set_xlabel('K (clusters)')
ax2.set_ylabel('Silhouette Score')
ax2.legend(); ax2.grid(alpha=0.3)

# Graph 3 — Customer Clusters Scatter
ax3 = fig.add_subplot(2, 3, 3)
for i in range(K):
    mask = df['Cluster'] == i
    ax3.scatter(df.loc[mask, 'Annual Income (k$)'],
                df.loc[mask, 'Spending Score (1-100)'],
                c=COLORS[i], label=f'Cluster {i+1}', alpha=0.7, s=40)
ax3.scatter(centroids[:, 0], centroids[:, 1],
            c='black', marker='X', s=200, zorder=5, label='Centroids')
ax3.set_title('Customer Clusters (K=5)')
ax3.set_xlabel('Annual Income (k$)')
ax3.set_ylabel('Spending Score (1-100)')
ax3.legend(fontsize=7); ax3.grid(alpha=0.3)

# Graph 4 — Cluster Sizes
ax4 = fig.add_subplot(2, 3, 4)
counts = df['Cluster'].value_counts().sort_index()
bars = ax4.bar(range(K), counts.values, color=COLORS, edgecolor='white', lw=0.8)
for bar, val in zip(bars, counts.values):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha='center', fontsize=10)
ax4.set_xticks(range(K))
ax4.set_xticklabels([f'Cluster {i+1}' for i in range(K)])
ax4.set_title('Cluster Sizes')
ax4.set_ylabel('Number of Customers')
ax4.grid(alpha=0.3, axis='y')

# Graph 5 — Avg Income vs Spending Score
ax5 = fig.add_subplot(2, 3, 5)
x_pos = np.arange(K)
w = 0.35
ax5.bar(x_pos - w/2, stats['Avg_Income'],   w, label='Avg Income',   color='#3266ad', alpha=0.85)
ax5.bar(x_pos + w/2, stats['Avg_Spending'], w, label='Avg Spending',  color='#d85a30', alpha=0.85)
ax5.set_xticks(x_pos)
ax5.set_xticklabels([f'Cluster {i+1}' for i in range(K)])
ax5.set_title('Avg Income vs Spending Score')
ax5.set_ylabel('Value')
ax5.legend(); ax5.grid(alpha=0.3, axis='y')

# Graph 6 — Gender Distribution
ax6 = fig.add_subplot(2, 3, 6)
gender = df.groupby(['Cluster', 'Genre']).size().unstack(fill_value=0)
male   = gender.get('Male',   pd.Series([0]*K))
female = gender.get('Female', pd.Series([0]*K))
ax6.bar(range(K), male.values,   label='Male',   color='#3266ad', alpha=0.85)
ax6.bar(range(K), female.values, label='Female', color='#993556', alpha=0.85,
        bottom=male.values)
ax6.set_xticks(range(K))
ax6.set_xticklabels([f'Cluster {i+1}' for i in range(K)])
ax6.set_title('Gender Distribution per Cluster')
ax6.set_ylabel('Count')
ax6.legend(); ax6.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('kmeans_full_output.png', dpi=150, bbox_inches='tight')
plt.show()
print("Done! Plot saved as kmeans_full_output.png")
