from pathlib import Path
import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, make_scorer)

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / 'figures'
FIGURES.mkdir(exist_ok=True)

# 1. Load and audit the data.
data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
pd.set_option('display.max_columns', None)
print('First 10 rows:\n', df.head(10).to_string())
print('Dimensions:', df.shape, '| Features:', len(data.feature_names))
print('Summary statistics:\n', df.describe().T.to_string())
print('Labels:', dict(enumerate(data.target_names)))
print('Missing values by column:\n', df.isna().sum().to_string())
print('Duplicate rows:', df.duplicated().sum())
# Remove exact duplicates before splitting to avoid cross-set duplication.
df = df.drop_duplicates()
X = df.drop(columns='target')
y = df['target']
if X.isna().any().any() or y.isna().any():
    raise ValueError('Unexpected missing dataset values')

# 2. Split before feature analysis or model selection.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print('Training/test shapes:', X_train.shape, X_test.shape)
print('Training labels:', y_train.value_counts().sort_index().to_dict())
print('Overall labels:', y.value_counts().sort_index().to_dict())

# Visualize overall class counts; feature analysis uses training data only.
fig, ax = plt.subplots(figsize=(5, 4))
y.value_counts().sort_index().rename(index={0: 'Malignant (0)', 1: 'Benign (1)'}).plot.bar(ax=ax, rot=0)
ax.set(ylabel='Samples', title='Class distribution')
fig.tight_layout(); fig.savefig(FIGURES / 'class_distribution.png', dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(12, 10))
heat = ax.imshow(X_train.corr(), cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(30), X.columns, rotation=90, fontsize=7)
ax.set_yticks(range(30), X.columns, fontsize=7)
ax.set_title('Training feature correlations (Pearson)')
fig.colorbar(heat, ax=ax); fig.tight_layout()
fig.savefig(FIGURES / 'correlation_heatmap.png', dpi=150); plt.close(fig)
features = X_train.corrwith(y_train).abs().nlargest(5)
print('Five informative features (absolute target correlation):\n', features.to_string())
print('Training class means for these features:\n', X_train[features.index].groupby(y_train).mean().to_string())
print('Observation 1: benign samples are more common than malignant samples.')
print('Observation 2: the five listed features have strong absolute target correlations; this is association, not causation.')

# 3. Compare models using the same training folds.
models = {
    'Dummy': Pipeline([('classifier', DummyClassifier(strategy='most_frequent'))]),
    'Logistic Regression': Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42))]),
    'Random Forest': Pipeline([('classifier', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))])
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {'accuracy': 'accuracy', 'precision_malignant': make_scorer(precision_score, pos_label=0, zero_division=0),
           'recall_malignant': make_scorer(recall_score, pos_label=0, zero_division=0),
           'f1_malignant': make_scorer(f1_score, pos_label=0, zero_division=0),
           'recall_benign': make_scorer(recall_score, pos_label=1, zero_division=0)}
rows = []
for name, pipeline in models.items():
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
    rows.append({'model': name, **{metric: scores['test_' + metric].mean() for metric in scoring}})
comparison = pd.DataFrame(rows).set_index('model')
comparison.to_csv(ROOT / 'cv_metrics.csv')
print('Mean CV metrics:\n', comparison.round(4).to_string())
# Prioritize malignant recall, then benign recall, then malignant F1.
selected = comparison.drop(index='Dummy').sort_values(
    ['recall_malignant', 'recall_benign', 'f1_malignant'], ascending=False).index[0]
model = models[selected]
print('Selected before test evaluation:', selected)

# Explore the threshold trade-off using out-of-fold training probabilities only.
probabilities = cross_val_predict(model, X_train, y_train, cv=cv, method='predict_proba')[:, 0]
tradeoff = []
for threshold in [0.3, 0.5, 0.7]:
    predicted = (probabilities <= threshold).astype(int)
    cm = confusion_matrix(y_train, predicted, labels=[0, 1])
    tradeoff.append({'threshold': threshold, 'malignant_recall': cm[0, 0] / cm[0].sum(),
                     'benign_false_alarm_rate': cm[1, 0] / cm[1].sum(), 'benign_false_alarms': int(cm[1, 0])})
print('Training OOF threshold illustration (not used to tune final model):\n', pd.DataFrame(tradeoff).to_string(index=False))

# 4. Final held-out evaluation; no changes to model after seeing test results.
model.fit(X_train, y_train)
pred = model.predict(X_test)
cm = confusion_matrix(y_test, pred, labels=[0, 1])
metrics = {'model': selected, 'accuracy': accuracy_score(y_test, pred),
           'precision_malignant': precision_score(y_test, pred, pos_label=0, zero_division=0),
           'recall_malignant': recall_score(y_test, pred, pos_label=0, zero_division=0),
           'f1_malignant': f1_score(y_test, pred, pos_label=0, zero_division=0),
           'recall_benign': recall_score(y_test, pred, pos_label=1, zero_division=0),
           'missed_malignant': int(cm[0, 1]), 'benign_false_alarms': int(cm[1, 0]),
           'confusion_matrix': cm.tolist(), 'threshold_tradeoff': tradeoff,
           'informative_features': features.to_dict()}
print('Final test metrics:\n', json.dumps(metrics, indent=2))
print(f'Malignant recall = {cm[0,0]}/({cm[0,0]}+{cm[0,1]}) = {metrics["recall_malignant"]:.4f}')
errors = X_test.loc[y_test != pred].copy()
errors['actual'] = y_test[y_test != pred]
errors['predicted'] = pred[y_test.to_numpy() != pred]
print('Misclassified test rows (dataset indices):\n', errors[['actual', 'predicted']].to_string())
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=['Malignant (0)', 'Benign (1)']).plot(ax=ax, colorbar=False)
ax.set_title('Held-out test confusion matrix'); fig.tight_layout()
fig.savefig(FIGURES / 'confusion_matrix.png', dpi=150); plt.close(fig)
(ROOT / 'test_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')

# 5. Save fitted pipeline and a public dataset example in feature order.
joblib.dump(model, ROOT / 'model.joblib', compress=3)
(ROOT / 'example_input.json').write_text(json.dumps(X_train.iloc[0].tolist(), indent=2) + '\n')
print('Saved pipeline and example input.')
