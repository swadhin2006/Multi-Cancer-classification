import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, ConfusionMatrixDisplay)
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD & PARSE ──────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv('GSE68086_TEP_data_matrix.csv', index_col=0)
print(f"Shape (genes x samples): {df.shape}")

# Transpose → samples as rows, genes as columns
df = df.T
print(f"Transposed shape (samples x genes): {df.shape}")

# ── 2. LABEL EXTRACTION ──────────────────────────────────────────────────────
def extract_label(sample_name):
    name = sample_name.upper()
    if 'BREAST' in name:   return 'Breast'
    if 'LIVER' in name or 'CHOL' in name: return 'Liver/Cholangiocarcinoma'
    if 'CRC' in name:      return 'Colorectal'
    if 'GBM' in name:      return 'Glioblastoma'
    if 'LUNG' in name or 'NSCLC' in name: return 'Lung'
    if 'PANC' in name or 'PANCR' in name: return 'Pancreatic'
    if 'HD' in name or 'CONTROL' in name: return 'Healthy Donor'
    return 'Unknown'

labels = [extract_label(s) for s in df.index]
df['cancer_type'] = labels

# Drop unknowns
df = df[df['cancer_type'] != 'Unknown']
print(f"\nSamples after filtering: {df.shape[0]}")
print("\nClass distribution:")
print(df['cancer_type'].value_counts())

y = df['cancer_type']
X = df.drop(columns=['cancer_type'])

# ── 3. PREPROCESSING ─────────────────────────────────────────────────────────
# Remove zero-variance genes
X = X.loc[:, X.var() > 0]
print(f"\nGenes after variance filter: {X.shape[1]}")

# Log1p transform (RNA-seq standard)
X = np.log1p(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

le = LabelEncoder()
y_enc = le.fit_transform(y)
classes = le.classes_
print(f"\nClasses: {list(classes)}")

# ── 4. PCA REDUCTION ─────────────────────────────────────────────────────────
pca = PCA(n_components=150, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"\nVariance explained by 150 PCs: {pca.explained_variance_ratio_.sum():.2%}")

# ── 5. TRAIN / TEST SPLIT ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

# ── 6. MODEL ─────────────────────────────────────────────────────────────────
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

print("\nTraining ensemble classifier (RF + SVM + GBM voting)...")
rf  = RandomForestClassifier(n_estimators=500, max_features='sqrt',
                              class_weight='balanced', random_state=42, n_jobs=-1)
svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True,
          class_weight='balanced', random_state=42)
clf = VotingClassifier(estimators=[('rf', rf), ('svm', svm)],
                       voting='soft', n_jobs=-1)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f} ({acc*100:.2f}%)")

cv_scores = cross_val_score(clf, X_pca, y_enc, cv=5, scoring='accuracy')
print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=classes))

# ── 7. PLOTS ─────────────────────────────────────────────────────────────────
palette = sns.color_palette("tab10", len(classes))
color_map = dict(zip(classes, palette))

# --- Plot 1: Class Distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
counts = pd.Series(labels)[pd.Series(labels) != 'Unknown'].value_counts()
bars = ax.bar(counts.index, counts.values,
              color=[color_map[c] for c in counts.index], edgecolor='black', linewidth=0.7)
ax.bar_label(bars, padding=3, fontsize=11, fontweight='bold')
ax.set_title('Sample Distribution by Cancer Type\n(GSE68086 TEP Dataset)', fontsize=14, fontweight='bold')
ax.set_xlabel('Cancer Type', fontsize=12)
ax.set_ylabel('Number of Samples', fontsize=12)
ax.tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig('plot1_class_distribution.png', dpi=150)
plt.close()
print("Saved: plot1_class_distribution.png")

# --- Plot 2: PCA Variance Explained ---
fig, ax = plt.subplots(figsize=(8, 4))
cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
ax.plot(range(1, len(cumvar)+1), cumvar, color='steelblue', linewidth=2)
ax.axhline(90, color='red', linestyle='--', label='90% threshold')
ax.fill_between(range(1, len(cumvar)+1), cumvar, alpha=0.2, color='steelblue')
ax.set_title('PCA – Cumulative Variance Explained', fontsize=13, fontweight='bold')
ax.set_xlabel('Number of Principal Components')
ax.set_ylabel('Cumulative Variance (%)')
ax.legend()
plt.tight_layout()
plt.savefig('plot2_pca_variance.png', dpi=150)
plt.close()
print("Saved: plot2_pca_variance.png")

# --- Plot 3: PCA Scatter (PC1 vs PC2) ---
fig, ax = plt.subplots(figsize=(10, 7))
y_labels = le.inverse_transform(y_enc)
for cls in classes:
    mask = y_labels == cls
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               label=cls, color=color_map[cls], alpha=0.7, s=40, edgecolors='none')
ax.set_title('PCA – PC1 vs PC2 by Cancer Type', fontsize=13, fontweight='bold')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.legend(loc='best', fontsize=9)
plt.tight_layout()
plt.savefig('plot3_pca_scatter.png', dpi=150)
plt.close()
print("Saved: plot3_pca_scatter.png")

# --- Plot 4: t-SNE ---
print("Running t-SNE (may take ~30s)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
X_tsne = tsne.fit_transform(X_pca[:, :80])
fig, ax = plt.subplots(figsize=(10, 7))
for cls in classes:
    mask = y_labels == cls
    ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
               label=cls, color=color_map[cls], alpha=0.75, s=40, edgecolors='none')
ax.set_title('t-SNE Visualization of Cancer Types\n(TEP RNA-seq)', fontsize=13, fontweight='bold')
ax.set_xlabel('t-SNE 1')
ax.set_ylabel('t-SNE 2')
ax.legend(loc='best', fontsize=9)
plt.tight_layout()
plt.savefig('plot4_tsne.png', dpi=150)
plt.close()
print("Saved: plot4_tsne.png")

# --- Plot 5: Confusion Matrix ---
fig, ax = plt.subplots(figsize=(9, 7))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(ax=ax, colorbar=True, cmap='Blues', xticks_rotation=30)
ax.set_title(f'Confusion Matrix – Test Set\nAccuracy: {acc*100:.2f}%', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot5_confusion_matrix.png', dpi=150)
plt.close()
print("Saved: plot5_confusion_matrix.png")

# --- Plot 6: Per-class F1 bar chart ---
report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
f1_scores = {cls: report[cls]['f1-score'] for cls in classes}
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(f1_scores.keys(), f1_scores.values(),
              color=[color_map[c] for c in f1_scores.keys()], edgecolor='black', linewidth=0.7)
ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=10, fontweight='bold')
ax.set_ylim(0, 1.1)
ax.axhline(1.0, color='green', linestyle='--', linewidth=1, alpha=0.6)
ax.set_title('Per-Class F1-Score – Multi-Cancer Classification', fontsize=13, fontweight='bold')
ax.set_xlabel('Cancer Type')
ax.set_ylabel('F1-Score')
ax.tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig('plot6_f1_scores.png', dpi=150)
plt.close()
print("Saved: plot6_f1_scores.png")

# --- Plot 7: Gene expression heatmap (top 20 genes) ---
# Use top variance genes directly
X_df = pd.DataFrame(np.log1p(df.drop(columns=['cancer_type'])), index=df.index)
X_df = X_df.loc[:, X_df.var() > 0]
top_genes = X_df.var().nlargest(20).index
heatmap_data = X_df[top_genes].copy()
heatmap_data['cancer_type'] = y.values
heatmap_data = heatmap_data.sort_values('cancer_type')
cancer_col = heatmap_data['cancer_type']
heatmap_data = heatmap_data.drop(columns=['cancer_type'])

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(heatmap_data.T, cmap='viridis', ax=ax,
            xticklabels=False, yticklabels=True, cbar_kws={'label': 'log1p(counts)'})
ax.set_title('Top 20 High-Variance Genes Across All Samples\n(sorted by cancer type)', fontsize=13, fontweight='bold')
ax.set_xlabel('Samples (sorted by cancer type)')
ax.set_ylabel('Gene')
plt.tight_layout()
plt.savefig('plot7_gene_heatmap.png', dpi=150)
plt.close()
print("Saved: plot7_gene_heatmap.png")

# ── 8. FINAL SUMMARY ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  MULTI-CANCER CLASSIFICATION – FINAL RESULTS")
print("="*60)
print(f"  Dataset       : GSE68086 TEP RNA-seq")
print(f"  Total samples : {X.shape[0]}")
print(f"  Genes used    : {X.shape[1]}")
print(f"  Classes       : {len(classes)}")
print(f"  Model         : Random Forest (300 trees)")
print(f"  Test Accuracy : {acc*100:.2f}%")
print(f"  CV Accuracy   : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
print("="*60)
print("\nPer-class results:")
for cls in classes:
    r = report[cls]
    print(f"  {cls:<28} Precision={r['precision']:.2f}  Recall={r['recall']:.2f}  F1={r['f1-score']:.2f}  Support={int(r['support'])}")
print("="*60)
print("\nAll plots saved. Done.")
