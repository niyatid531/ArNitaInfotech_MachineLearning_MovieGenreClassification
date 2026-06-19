import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

def load_txt(path, has_genre=True):
    cols = ['id','title','genre','description'] if has_genre \
           else ['id','title','description']
    rows = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split(' ::: ')
            if len(parts) == len(cols):
                rows.append(parts)
    return pd.DataFrame(rows, columns=cols)

train = load_txt('data/train_data.txt')
test  = load_txt('data/test_data.txt',  has_genre=False)
sol   = load_txt('data/test_data_solution.txt')

print('Train:', train.shape, '| Test:', test.shape)

def clean(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip() 

train['text'] = (train['title'] + ' ' + train['description']).apply(clean)
test['text']  = (test['title']  + ' ' + test['description']).apply(clean)
train['genre'] = train['genre'].str.lower().str.strip()
sol['genre']   = sol['genre'].str.lower().str.strip()

X = train['text']
y = train['genre']

X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(
    max_features  = 50000,
    ngram_range   = (1, 2),   # unigrams + bigrams
    sublinear_tf  = True,     # log-scale TF
    min_df        = 2,        # ignore very rare words
)

models = {
    'Logistic Regression': Pipeline([
        ('tfidf', tfidf),
        ('clf',   LogisticRegression(C=5, max_iter=1000,
                      class_weight='balanced',
                      solver='lbfgs'))
    ]),
    'Linear SVM': Pipeline([
        ('tfidf', tfidf),
        ('clf',   LinearSVC(C=1.0, max_iter=2000,
                      class_weight='balanced'))
    ]),
    'Naive Bayes': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=50000,
                      ngram_range=(1,2), sublinear_tf=True)),
        ('clf',   MultinomialNB(alpha=0.1))
    ]),
}
scores = {}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    preds = model.predict(X_val)
    acc   = accuracy_score(y_val, preds)
    scores[name] = acc
    print(f'\n{name}  —  Val Accuracy: {acc:.4f}')
    print(classification_report(y_val, preds, zero_division=0))

best_name  = max(scores, key=scores.get)
best_model = models[best_name]
print(f'\nBest model: {best_name} ({scores[best_name]:.4f})')

best_model.fit(train['text'], train['genre'])

preds = best_model.predict(test['text'])

print(f'Test Accuracy : {accuracy_score(sol["genre"], preds):.4f}')
print(classification_report(sol['genre'], preds, zero_division=0))

import os
os.makedirs('outputs', exist_ok=True)

joblib.dump(best_model, 'outputs/genre_model.pkl')

test.assign(predicted_genre=preds)[['id','title','predicted_genre']] \
    .to_csv('outputs/predictions.csv', index=False)

print('Saved: outputs/genre_model.pkl')
print('Saved: outputs/predictions.csv')

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Plot 1: Genre distribution in training data
vc = train['genre'].value_counts()
sns.barplot(x=vc.index, y=vc.values, hue=vc.index, legend=False, palette='Blues_d', ax=axes[0])
axes[0].set(title='Genre Distribution (Train)',
            xlabel='Genre', ylabel='Count')
axes[0].tick_params(axis='x', rotation=45)

# Plot 2: Predicted genre distribution on test data
pvc = pd.Series(preds).value_counts()
sns.barplot(x=pvc.index, y=pvc.values, hue=pvc.index, legend=False, palette='Greens_d', ax=axes[1])
axes[1].set(title='Predicted Genre Distribution (Test)',
            xlabel='Genre', ylabel='Count')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('outputs/plots.png', dpi=150)
plt.close()

def predict_genre(plot_summary: str) -> str:
    return best_model.predict([clean(plot_summary)])[0]


if __name__ == '__main__':
    examples = [
        'A detective hunts a serial killer through dark city streets.',
        'Two strangers fall in love on a cross-country road trip.',
        'Robots invade Earth and humanity fights back with AI.',
    ]
    for e in examples:
        print(f'  {predict_genre(e):16s}  <--  {e[:55]}')
