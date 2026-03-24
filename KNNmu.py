import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

# Ucitavanje skupa podataka
train_df = pd.read_csv('Corona_NLP_train.csv', encoding='latin-1')
test_df = pd.read_csv('Corona_NLP_test.csv', encoding='latin-1')

# Mapiranje labela na 3 klase
label_map = {
    "Extremely Negative": "Negative",
    "Negative": "Negative",
    "Neutral": "Neutral",
    "Positive": "Positive",
    "Extremely Positive": "Positive"
}

train_df['Sentiment'] = train_df['Sentiment'].map(label_map)
test_df['Sentiment'] = test_df['Sentiment'].map(label_map)

# Podela train skupa na trening i test deo
X_train, X_test, y_train, y_test = train_test_split(
    train_df['OriginalTweet'],
    train_df['Sentiment'],
    random_state=0
)

# Izdvajanje znacajki iz tekstualnih podataka
vectorizer = CountVectorizer(stop_words='english')
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

# Pretvaranje znacajki u TF-IDF
tfidf_transformer = TfidfTransformer()
X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts)
X_test_tfidf = tfidf_transformer.transform(X_test_counts)

# Treniranje KNN klasifikatora
clf = KNeighborsClassifier(n_neighbors=5)
clf.fit(X_train_tfidf, y_train)

# Predikcije za trening skup
y_train_pred = clf.predict(X_train_tfidf)

# Predikcije za test skup
y_test_pred = clf.predict(X_test_tfidf)

# Metrike za trening skup
print("=== TRENING SKUP ===")
print("Accuracy:", accuracy_score(y_train, y_train_pred))
print("Precision:", precision_score(y_train, y_train_pred, average='weighted'))
print("Recall:", recall_score(y_train, y_train_pred, average='weighted'))
print("F1 Score:", f1_score(y_train, y_train_pred, average='weighted'))

# Metrike za test skup
print("\n=== TEST SKUP ===")
print("Accuracy:", accuracy_score(y_test, y_test_pred))
print("Precision:", precision_score(y_test, y_test_pred, average='weighted'))
print("Recall:", recall_score(y_test, y_test_pred, average='weighted'))
print("F1 Score:", f1_score(y_test, y_test_pred, average='weighted'))

# Labele za matricu konfuzije
labels = sorted(list(set(y_train) | set(y_test)))

# Matrice konfuzije
confusion_mat_train = confusion_matrix(y_train, y_train_pred, labels=labels)
confusion_mat_test = confusion_matrix(y_test, y_test_pred, labels=labels)

# Crtanje obe matrice
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Matrica za trening skup
axes[0].imshow(confusion_mat_train)
axes[0].grid(False)
axes[0].set_title("Confusion Matrix - Trening skup")
axes[0].set_xticks(range(len(labels)))
axes[0].set_yticks(range(len(labels)))
axes[0].set_xticklabels(labels)
axes[0].set_yticklabels(labels)
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

for i in range(len(labels)):
    for j in range(len(labels)):
        axes[0].text(j, i, confusion_mat_train[i, j], ha='center', va='center', color='white')

# Matrica za test skup
axes[1].imshow(confusion_mat_test)
axes[1].grid(False)
axes[1].set_title("Confusion Matrix - Test skup")
axes[1].set_xticks(range(len(labels)))
axes[1].set_yticks(range(len(labels)))
axes[1].set_xticklabels(labels)
axes[1].set_yticklabels(labels)
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

for i in range(len(labels)):
    for j in range(len(labels)):
        axes[1].text(j, i, confusion_mat_test[i, j], ha='center', va='center', color='white')

plt.tight_layout()
plt.show()