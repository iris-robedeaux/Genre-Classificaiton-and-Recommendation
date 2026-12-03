"""Reproduce the GenreClassifier setup (5 and 10 genres, Spotify features, SVC)
on this CSV, and score our unsupervised clustering on exactly the same songs."""
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SETS = {
    "5 genres": ["classical", "progressive bluegrass", "rock", "rap", "r&b"],
    "10 genres": ["classical", "progressive bluegrass", "rock", "rap", "r&b",
                  "tropical house", "pop", "baroque", "serialism", "hip hop"],
}
FEATS = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
         "acousticness", "instrumentalness", "liveness", "valence", "tempo"]

df = pd.read_csv(sys.argv[1])
for c in FEATS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=FEATS)
df["genre"] = df["genre"].str.lower()
tags = df.groupby("id")["genre"].apply(set)
songs = df.drop_duplicates("id").set_index("id")[FEATS]
print("unique songs:", len(songs))

cv = StratifiedKFold(5, shuffle=True, random_state=24)
for name, genres in SETS.items():
    # Keep songs tagged with exactly one of the target genres (an unambiguous label)
    hit = tags.apply(lambda s: [g for g in genres if g in s])
    one = hit[hit.apply(len) == 1].str[0]
    X = StandardScaler().fit_transform(songs.loc[one.index])
    y = one.values
    counts = pd.Series(y).value_counts()
    print(f"\n== {name}: {len(y)} songs ({len(hit[hit.apply(len) > 1])} with 2+ target tags dropped)")
    print("per genre:", counts.to_dict())
    print(f"majority baseline: {counts.iloc[0] / len(y):.3f}   chance (1/{len(genres)}): {1/len(genres):.3f}")

    svc = SVC(kernel="rbf", C=1.0)
    acc = cross_val_score(svc, X, y, cv=cv)
    bal = cross_val_score(svc, X, y, cv=cv, scoring="balanced_accuracy")
    print(f"SVC (supervised) 5-fold accuracy: {acc.mean():.3f} ± {acc.std():.3f}   balanced: {bal.mean():.3f}")

    # Unsupervised: Ward with k = number of genres, labels never used to fit
    Z = linkage(X, "ward")
    c = fcluster(Z, len(genres), "maxclust")
    t = pd.crosstab(c, y)
    r, cc = linear_sum_assignment(-t.values)
    print(f"Ward k={len(genres)} (unsupervised): purity {t.max(axis=1).sum()/len(y):.3f}   "
          f"matched accuracy {t.values[r, cc].sum()/len(y):.3f}   "
          f"ARI {adjusted_rand_score(y, c):.3f}   NMI {normalized_mutual_info_score(y, c):.3f}")
