# -*- coding: utf-8 -*-


# Imports


import pandas as pd
import numpy as np
import re
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import make_scorer, f1_score, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from scipy.cluster.hierarchy import dendrogram, linkage

"""# Exploratory Data Analysis"""

df = pd.read_csv('data.csv')

df

df.describe()

df['min_weight_missing'] = df['min_weight'].isnull().values
df['max_weight_missing'] = df['max_weight'].isnull().values
df['min_expectancy_missing'] = df['min_expectancy'].isnull().values
df['max_expectancy_missing'] = df['max_expectancy'].isnull().values
df['grooming_missing'] = df['grooming_frequency_value'].isnull().values
df['shedding_missing'] = df['shedding_value'].isnull().values
df['energy_missing'] = df['energy_level_value'].isnull().values
df['trainability_missing'] = df['trainability_value'].isnull().values
df['demeanor_missing'] = df['demeanor_value'].isnull().values

"""# Numerical model"""

#logistic regresission
numerical_features = [
    "min_height", "max_height",
    "min_weight", "max_weight",
    "min_expectancy", "max_expectancy",
    "grooming_frequency_value",
    "shedding_value",
    "energy_level_value",
    "trainability_value",
    "demeanor_value"
]

missing_indicators = [
    "min_weight_missing",
    "max_weight_missing",
    "min_expectancy_missing",
    "max_expectancy_missing",
    "grooming_missing",
    "shedding_missing",
    "energy_missing",
    "trainability_missing",
    "demeanor_missing"
]

X_numerical = df[numerical_features + missing_indicators]
y_numerical = df["group"]

pipeline_num1 = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        multi_class="multinomial",
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

cv_num1 = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro"
}

results_num1 = cross_validate(
    pipeline_num1,
    X_numerical,
    y_numerical,
    cv=cv_num1,
    scoring=scoring,
    return_train_score=False
)

print("Accuracy:", np.mean(results_num1["test_accuracy"]))
print("Macro F1:", np.mean(results_num1["test_f1_macro"]))

print("Accuracy std:", np.std(results_num1["test_accuracy"]))

#gradient boosting
pipeline_num2 = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=5,
            max_iter=300,
            random_state=42
        ))
    ]
)
cv_num2 = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": make_scorer(f1_score, average="macro")
}


results_num2 = cross_validate(
    pipeline_num2,
    X_numerical,
    y_numerical,
    cv=cv_num2,
    scoring=scoring,
    return_train_score=False
)


print(f"Accuracy: {results_num2['test_accuracy'].mean():.3f}")
print(f"Macro F1: {results_num2['test_macro_f1'].mean():.3f}")
print(f"Accuracy std: {results_num2['test_accuracy'].std():.3f}")

"""# Text cleaning"""

df["text"] = df["description"] + " " + df["temperament"] #combining description and temperament
df["text"] = (df["text"].astype(str))
df["text"] = df["text"].str.lower() #lowercasing

"""No missing text"""

def clean_description(text):

    text = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', ' ', text)

    text = re.sub(r'\b\d+\s*(to|-|–)\s*\d+\b', ' ', text)

    text = re.sub(r'\b\d+(\.\d+)?\b', ' ', text)

    text = re.sub(
        r'\b(inches?|pounds?|pound?|lbs?|kg|kilograms?|cm|centimeters?|feet|foot|ft|contact)\b',
        ' ',
        text
    )

    text = re.sub(r'[^\w\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()



def remove_filler_words_and_lemmatize(text):

    tokens = text.split()

    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and len(token) > 2
    ]

    return " ".join(cleaned_tokens)

df["text"] = df["text"].apply(clean_description)
df["clean_text_with_fillers"] = df["text"].copy()
df["text"] = df["text"].apply(remove_filler_words_and_lemmatize)

print(df["text"][0])

"""# Text based model"""

X_text = df["text"]
y_text = df["group"]

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2
)

clf = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)
cv_text1 = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


pipeline_text1 = Pipeline([
    ("tfidf", tfidf),
    ("clf", clf)
])

scores = cross_validate(
    pipeline_text1,
    X_text,
    y_text,
    cv=cv_text1,
    scoring=["accuracy", "f1_macro"],
    return_train_score=False
)

print("Accuracy:", scores["test_accuracy"].mean())
print("Macro F1:", scores["test_f1_macro"].mean())
print("Accuracy std:", scores["test_accuracy"].std())

#same model without filler words removal and lemmatization
X_text2 = df["clean_text_with_fillers"]
y_text2 = df["group"]

tfidf2 = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2
)

clf2 = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)
cv_text22 = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


pipeline_text22 = Pipeline([
    ("tfidf", tfidf2),
    ("clf", clf2)
])

scores2 = cross_validate(
    pipeline_text22,
    X_text2,
    y_text2,
    cv=cv_text22,
    scoring=["accuracy", "f1_macro"],
    return_train_score=False
)

print("Accuracy:", scores2["test_accuracy"].mean())
print("Macro F1:", scores2["test_f1_macro"].mean())
print("Accuracy std:", scores2["test_accuracy"].std())

"""# Text based model analysis"""

y_pred = cross_val_predict(pipeline_text1, X_text, y_text, cv=cv_text1)
print(classification_report(y_text, y_pred))

labels = sorted(y_text.unique())
cm = confusion_matrix(y_text, y_pred, labels=labels)

cm_df = pd.DataFrame(cm, index=labels, columns=labels)
cm_df


plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation="nearest", cmap="Reds")
plt.xticks(range(len(labels)), labels, rotation=90)
plt.yticks(range(len(labels)), labels)
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (Text Model)")
plt.tight_layout()
plt.show()

results_groups = pd.DataFrame({
    "true_group": y_text,
    "predicted_group": y_pred,
    "description": X_text
})

errors = results_groups[results_groups["true_group"] != results_groups["predicted_group"]]
errors

errors[
    (errors["true_group"] == "Herding Group") &
    (errors["predicted_group"] == "Working Group")
]

errors[(errors["true_group"] == "Miscellaneous Class")]

errors[(errors["true_group"] == "Non-Sporting Group") &(errors["predicted_group"] != "Non-Sporting Group")]

correct = results_groups[results_groups["true_group"] == results_groups["predicted_group"]]

correct[correct["true_group"] == "Foundation Stock Service"].head(5)

"""# Text based model with transfer learning"""

model = SentenceTransformer('all-MiniLM-L6-v2')
descriptions = df["clean_text_with_fillers"].tolist()
embeddings = model.encode(descriptions, show_progress_bar=True)

X = embeddings
y = df['group']


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf = LogisticRegression(max_iter=1000)
accuracy_scores = []
macro_f1_scores = []

for train_idx, test_idx in skf.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    accuracy_scores.append(acc)
    macro_f1_scores.append(f1)

print("Accuracy:", np.mean(accuracy_scores))
print("Macro F1:", np.mean(macro_f1_scores))
print("Accuracy std:", np.std(accuracy_scores))

"""# Model with numerical features and text"""

text_col = "text"
num_cols = numerical_features+missing_indicators

X = df[[text_col] + num_cols]
y = df["group"]


text_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2
    ))
])


num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


preprocessor = ColumnTransformer([
    ("text", text_pipeline, text_col),
    ("num", num_pipeline, num_cols)
])


clf = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("clf", clf)
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_validate(
    pipeline,
    X,
    y,
    cv=cv,
    scoring=["accuracy", "f1_macro"],
    return_train_score=False
)

print("Accuracy:", scores["test_accuracy"].mean())
print("Macro F1:", scores["test_f1_macro"].mean())
print("Accuracy std:", scores["test_accuracy"].std())

"""# K-means clustering using descriptions"""

tfidf = TfidfVectorizer(
    min_df=2,
    ngram_range=(1, 2)
)

X_tfidf = tfidf.fit_transform(df["text"])


sil_scores = {}

for k in range(4, 13):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X_tfidf)
    sil_scores[k] = silhouette_score(X_tfidf, labels)

print(sil_scores)
plt.plot(sil_scores.keys(), sil_scores.values())
plt.show()

k = 4

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=20
)

df["cluster"] = kmeans.fit_predict(X_tfidf)

df["cluster"].value_counts().sort_index()

feature_names = np.array(tfidf.get_feature_names_out())

for i in range(k):
    center = kmeans.cluster_centers_[i]
    top_idx = center.argsort()[-10:][::-1]
    print(f"\nCluster {i}:")
    print(", ".join(feature_names[top_idx]))

pd.crosstab(df["cluster"], df["group"])

"""# Hierarchical clustering"""

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2
)

X_text = df["text"].tolist()
X_tfidf = tfidf.fit_transform(X_text)


dist_matrix = cosine_distances(X_tfidf)
Z = linkage(dist_matrix, method="ward")


groups = df["group"].tolist()
unique_groups = sorted(df["group"].unique())


colors = plt.cm.tab10(np.linspace(0, 1, len(unique_groups)))
group_to_color = {g: colors[i] for i, g in enumerate(unique_groups)}


def label_color_func(label_index):
    group = groups[label_index]
    return group_to_color[group]


plt.figure(figsize=(25, 10))
dendrogram(
    Z,
    leaf_rotation=90,
    leaf_font_size=8,
    link_color_func=lambda k: "black",
    color_threshold=0,
    labels=df["group"].tolist() )


ax = plt.gca()
xlbls = ax.get_xmajorticklabels()
for lbl in xlbls:
    group = lbl.get_text()
    lbl.set_color(group_to_color[group])

for group, color in group_to_color.items():
    plt.scatter([], [], color=color, label=group)

plt.legend(
    title="Breed Group",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.title("Hierarchical Clustering Dendrogram with Group-Colored Labels")
plt.tight_layout()
plt.show()