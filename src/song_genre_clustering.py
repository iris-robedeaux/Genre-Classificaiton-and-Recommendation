# %% [markdown]
# # Hierarchical Clustering of Songs into Genre-like Groups
# Uses audio features: danceability, energy, key, loudness, speechiness,
# acousticness, instrumentalness, liveness, valence, tempo.
#
# Note: clustering is unsupervised, so clusters are "genre-like" groups based on
# sound. We label them by inspecting each cluster's average feature profile, then
# check them against the genre tags in the CSV (see "Evaluate against genre tags").

# %% Imports
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Ellipse

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, adjusted_rand_score,
                             normalized_mutual_info_score,
                             homogeneity_completeness_v_measure)

sns.set_theme(style="whitegrid")

# %% Configuration
CSV_PATH = "./data/processed/song_genres_copy.csv"          # <-- change to your file
MAX_SONGS = 12000                # hierarchical clustering is O(n^2) in memory; sample if larger
LINKAGE_METHOD = "ward"         # 'ward', 'average', 'complete', 'single'
K_RANGE = range(2, 16)          # cluster counts to evaluate
N_CLUSTERS = 4               # set an int to override the automatically chosen k
RANDOM_STATE = 24
N_PERMUTATIONS = 50             # shuffles for the random-label baseline
FIG_DIR = Path("figures")       # every figure is also saved here
SHOW_PLOTS = False               # False = save figures only (e.g. when running headless)

FEATURES = [
    "danceability", "energy", "key", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]

FIG_DIR.mkdir(parents=True, exist_ok=True)


def finish_fig(name):
    """Save the current figure to FIG_DIR, then show or close it."""
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def show(table):
    """display() in notebooks, print() elsewhere."""
    try:
        display(table)  # noqa: F821 (exists in Jupyter / VS Code interactive)
    except NameError:
        print(table)

# %% Load data
df = pd.read_csv(CSV_PATH)
print("Shape:", df.shape)
missing = [c for c in FEATURES if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# --- Make sure every feature is numeric -------------------------------------
# 'key' is often stored as text (e.g. "C#", "A minor", "5"), so convert it to
# pitch-class integers 0-11 (C=0, C#=1, ... B=11).
NOTE_TO_PC = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "FB": 4,
    "F": 5, "E#": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
    "A#": 10, "BB": 10, "B": 11, "CB": 11,
}

def key_to_pitch_class(value):
    """Convert numbers or note names ('C#', 'Db', 'A minor', 'C#/Db') to 0-11."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper()
    try:
        return float(s) % 12
    except ValueError:
        pass
    first = s.replace("♯", "#").replace("♭", "B").split()[0].split("/")[0]
    return NOTE_TO_PC.get(first, np.nan)

df["key"] = df["key"].apply(key_to_pitch_class)

for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

bad = df[FEATURES].isna().sum()
if bad.any():
    print("Rows with unparseable/missing values (will be dropped):")
    print(bad[bad > 0])

df = df.dropna(subset=FEATURES)

# --- One row per song --------------------------------------------------------
# The CSV lists each song once per genre tag (up to 10 rows, identical audio
# features). drop_duplicates() alone keeps those copies because the genre and
# location columns differ, so the same song would be clustered several times.
# Collapse to one row per track id and keep every tag in a list.
ID_COL = "id" if "id" in df.columns else None
GENRE_COL = "genre" if "genre" in df.columns else None
if ID_COL:
    n_rows = len(df)
    agg = {c: "first" for c in df.columns if c not in (ID_COL, GENRE_COL)}
    if GENRE_COL:
        agg[GENRE_COL] = lambda s: sorted(set(s.dropna().astype(str).str.lower()))
    df = df.groupby(ID_COL, as_index=False, sort=False).agg(agg)
    if GENRE_COL:
        df = df.rename(columns={GENRE_COL: "genres"})
    print(f"Collapsed {n_rows} rows to {len(df)} unique songs")
else:
    df = df.drop_duplicates()
df = df.reset_index(drop=True)

if len(df) > MAX_SONGS:
    df = df.sample(MAX_SONGS, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"Sampled down to {MAX_SONGS} songs")

show(df[FEATURES].describe().T)

# %% Preprocess
# 'key' is cyclic (0-11, where 11 is adjacent to 0), so encode it as sin/cos
# rather than treating it as a plain number.
X = df[FEATURES].copy()
X["key_sin"] = np.sin(2 * np.pi * X["key"] / 12)
X["key_cos"] = np.cos(2 * np.pi * X["key"] / 12)
X = X.drop(columns="key")

feature_names = list(X.columns)
X_scaled = StandardScaler().fit_transform(X)

# %% Build the linkage matrix
Z = linkage(X_scaled, method=LINKAGE_METHOD)  # ward implies euclidean distance

# Cophenetic correlation: how faithfully the dendrogram preserves pairwise distances
coph_corr, _ = cophenet(Z, pdist(X_scaled))
print(f"Cophenetic correlation ({LINKAGE_METHOD}): {coph_corr:.3f}")

# %% Dendrogram (truncated so it stays readable)
plt.figure(figsize=(12, 6))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90,
           leaf_font_size=9, show_contracted=True)
plt.title(f"Hierarchical Clustering Dendrogram ({LINKAGE_METHOD} linkage, truncated)")
plt.xlabel("Cluster (size in parentheses if merged)")
plt.ylabel("Distance")
plt.tight_layout()
finish_fig("dendrogram")

# %% Choose number of clusters via silhouette score
scores = {}
for k in K_RANGE:
    labels_k = fcluster(Z, t=k, criterion="maxclust")
    if len(np.unique(labels_k)) > 1:
        scores[k] = silhouette_score(X_scaled, labels_k)

plt.figure(figsize=(8, 4))
plt.plot(list(scores.keys()), list(scores.values()), marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette score by k")
finish_fig("silhouette_by_k")

best_k = max(scores, key=scores.get)
k = N_CLUSTERS or best_k
print(f"Best k by silhouette: {best_k} (score {scores[best_k]:.3f}); using k = {k}")

# %% Assign clusters
df["cluster"] = fcluster(Z, t=k, criterion="maxclust")
print(df["cluster"].value_counts().sort_index())

# %% Cluster profiles (mean of the original features per cluster)
profile = df.groupby("cluster")[FEATURES].mean()
profile["n_songs"] = df["cluster"].value_counts().sort_index()
show(profile.round(3))

# Heatmap of z-scored cluster means shows what makes each cluster distinctive
z_profile = (profile[FEATURES] - profile[FEATURES].mean()) / profile[FEATURES].std(ddof=0)
plt.figure(figsize=(11, max(3, 0.6 * k + 2)))
sns.heatmap(z_profile, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Cluster feature profiles (z-scored across clusters)")
plt.ylabel("Cluster")
finish_fig(f"profiles_k{k}")

# %% Heuristic genre-style labels from each cluster's profile
def describe_cluster(row):
    """Rough, human-readable label from relative feature strengths."""
    tags = []
    if row["speechiness"] > 0.5:
        tags.append("Hip-Hop / Rap-like")
    if row["acousticness"] > 0.6 and row["energy"] < 0:
        tags.append("Acoustic / Folk-like")
    if row["instrumentalness"] > 0.7:
        tags.append("Instrumental / Ambient / Classical-like")
    if row["energy"] > 0.7 and row["loudness"] > 0.5:
        tags.append("Rock / Metal-like")
    if row["danceability"] > 0.7 and row["valence"] > 0.5:
        tags.append("Pop / Dance-like")
    if row["danceability"] > 0.7 and row["energy"] > 0.7:
        tags.append("Electronic / EDM-like")
    if row["liveness"] > 1.0:
        tags.append("Live recordings")
    return ", ".join(tags) if tags else "Mixed / Other"

# Use z-scores across clusters for relative thresholds on most features,
# but raw values for features that are already bounded and interpretable.
label_input = z_profile.copy()
for col in ["speechiness", "acousticness", "instrumentalness", "danceability", "valence"]:
    label_input[col] = profile[col]
label_input["energy"] = z_profile["energy"] * 0 + profile["energy"].values
label_input["loudness"] = z_profile["loudness"]

cluster_labels = {c: describe_cluster(label_input.loc[c]) for c in label_input.index}
for c, lab in cluster_labels.items():
    print(f"Cluster {c}: {lab}")

df["genre_guess"] = df["cluster"].map(cluster_labels)
print("\nTreat these labels as starting points and adjust after listening to samples.")

# %% Visualize clusters in 2D with PCA
pca = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca.fit_transform(X_scaled)

plt.figure(figsize=(9, 7))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=df["cluster"],
                palette="tab10", s=15, alpha=0.7, legend="full")
plt.title(f"Song clusters in PCA space "
          f"({pca.explained_variance_ratio_.sum():.0%} variance explained)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
finish_fig(f"pca_k{k}")

# %% Clustermap (rows are clustered too; uses a sample for speed)
sample_idx = np.random.RandomState(RANDOM_STATE).choice(
    len(df), size=min(300, len(df)), replace=False)
lut = dict(zip(sorted(df["cluster"].unique()),
               sns.color_palette("tab10", df["cluster"].nunique())))
row_colors = df.loc[sample_idx, "cluster"].map(lut).values

cm = sns.clustermap(pd.DataFrame(X_scaled[sample_idx], columns=feature_names),
                    method=LINKAGE_METHOD, row_colors=row_colors,
                    cmap="vlag", center=0, figsize=(10, 10))
cm.savefig(FIG_DIR / f"clustermap_k{k}.png", dpi=150)
plt.show() if SHOW_PLOTS else plt.close()

# %% [markdown]
# ## Evaluate against genre tags
# The CSV has 1,800+ fine-grained Spotify-style tags ("soft pop", "bubblegum pop",
# "old school thrash"...). Scoring clusters against those directly would punish
# the model for not separating labels that sound the same, and each song carries
# several tags. So we:
#   1. map every tag to one of ~13 broad families with keyword rules,
#   2. give each song a primary family (its most common family among its tags),
#   3. score clusters with single-label metrics (ARI, NMI, homogeneity /
#      completeness) and a multi-label hit rate that credits any matching tag,
#   4. compare with two baselines: shuffled cluster labels and k-means at the same k.
# Tags are usually assigned per artist, not per track, so perfect agreement is
# not expected even from a perfect audio model.

# %% Map fine-grained tags to broad families
# Rules are checked in order; the first match wins (so "pop rap" -> Hip-hop,
# "pop punk" -> Rock, "dance pop" -> Pop, "tropical house" -> Electronic).
FAMILY_RULES = [
    ("Religious",         r"worship|gospel|\bccm\b|christian|hymn"),
    ("Hip-hop / Rap",     r"hip hop|\brap\b|\btrap\b|drill|grime|phonk|boom bap|crunk"),
    ("Classical",         r"classical|baroque|early music|orchestra|opera|choir|choral|chamber|"
                          r"romantic|renaissance|symphon|string quartet|minimalism|medieval|"
                          r"harpsichord|violin|cello|organ|impressionism|modernism|barock|"
                          r"requiem|lute|viol|piano|historically informed|serialism|"
                          r"avant-garde|acousmatic|galante|recorder|historical keyboard|"
                          r"musica antigua|modern performance|neoclassicism"),
    ("Ambient / New age", r"ambient|new age|meditation|sleep|binaural|432hz|background|healing|"
                          r"relaxative|lullaby|drone|calming|focus|drift|fourth world"),
    ("Latin",             r"latin|reggaeton|salsa|cumbia|bachata|tango|bolero|mexican|corrido|"
                          r"banda|sertanejo|\bmpb\b|forro|samba|bossa nova|flamenco|ranchera|"
                          r"mariachi|norteno|urbano"),
    ("Reggae / Afro",     r"reggae|dancehall|\bska\b|\bdub\b|afro|highlife|soca|azonto|"
                          r"amapiano|calypso"),
    ("Jazz / Blues",      r"jazz|blues|bebop|swing|big band|standards|ragtime|stride|"
                          r"free improvisation"),
    ("Country / Folk",    r"country|bluegrass|folk|americana|singer-songwriter|banjo|honky|"
                          r"newgrass|appalachian|cowboy|outlaw|string band|old-time|celtic|"
                          r"stomp and|jamgrass|mandolin|fingerstyle|roots|jig and reel|"
                          r"cosmic american|dulcimer|acoustic guitar"),
    ("R&B / Soul",        r"r&b|soul|urban contemporary|funk|motown|quiet storm|new jack|"
                          r"minneapolis sound"),
    ("Rock / Metal",      r"rock|metal|punk|grunge|hardcore|\bemo\b|shoegaze|thrash|screamo|"
                          r"doom|djent|sludge|stoner|beatlesque|jam band|mellow gold|"
                          r"permanent wave|british invasion|merseybeat|nwobhm"),
    ("Pop",               r"pop|boy band|girl group|idol|talent show|eurovision|cabaret|"
                          r"show tunes|broadway|neo mellow|lilith|operetta"),
    ("Electronic",        r"house|techno|trance|\bedm\b|electro|dubstep|dnb|drum and bass|"
                          r"\bidm\b|big room|garage|breakbeat|downtempo|chillwave|synthwave|"
                          r"hardstyle|jungle|trip hop|\bbass\b|bassline|disco|hi-nrg|dance|"
                          r"big beat|glitch|footwork|bmore|lo-fi|beats|vaporwave|moombahton|"
                          r"hands up|french touch|new rave|brostep|psychill|vapor|wonky|"
                          r"chill out"),
    ("Indie / Alt",       r"indie|alternative|\balt\b"),
]
FAMILY_ORDER = [f for f, _ in FAMILY_RULES] + ["Other"]
_COMPILED = [(f, re.compile(p)) for f, p in FAMILY_RULES]


def tag_family(tag):
    for fam, rx in _COMPILED:
        if rx.search(tag):
            return fam
    return "Other"


def primary_family(fams):
    """Most frequent family among a song's tags; ties go to the earlier rule.
    'Other' only wins if nothing else matched."""
    counts = Counter(f for f in fams if f != "Other") or Counter(fams)
    if not counts:
        return "Other"
    return max(counts, key=lambda f: (counts[f], -FAMILY_ORDER.index(f)))


HAS_GENRES = "genres" in df.columns
if HAS_GENRES:
    df["families"] = df["genres"].apply(lambda tags: sorted({tag_family(t) for t in tags}))
    df["primary_family"] = df["genres"].apply(
        lambda tags: primary_family([tag_family(t) for t in tags]))
    fam_counts = df["primary_family"].value_counts()
    print("Songs per primary family:")
    print(fam_counts.to_string())
else:
    print("No genre column found; skipping the genre evaluation.")

# %% Metrics: Ward clusters vs genre families, with baselines
def multilabel_hit_rate(clusters, families):
    """Each cluster is named after the family most of its songs carry (any tag).
    A song is a hit if that family is among its own families."""
    hits = 0
    for c in np.unique(clusters):
        members = families[clusters == c]
        top = Counter(f for fams in members for f in fams).most_common(1)[0][0]
        hits += sum(top in fams for fams in members)
    return hits / len(clusters)


def genre_scores(clusters, y, families):
    h, c, v = homogeneity_completeness_v_measure(y, clusters)
    return {"ARI": adjusted_rand_score(y, clusters),
            "NMI": normalized_mutual_info_score(y, clusters),
            "homogeneity": h, "completeness": c,
            "hit_rate": multilabel_hit_rate(clusters, families)}


if HAS_GENRES:
    y = df["primary_family"].values
    fam_sets = df["families"].values
    clusters = df["cluster"].values

    results = {f"Ward (k={k})": genre_scores(clusters, y, fam_sets)}

    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_scaled)
    df["kmeans_cluster"] = km.labels_ + 1
    results[f"K-means (k={k})"] = genre_scores(km.labels_, y, fam_sets)

    rng = np.random.RandomState(RANDOM_STATE)
    perm = pd.DataFrame([genre_scores(rng.permutation(clusters), y, fam_sets)
                         for _ in range(N_PERMUTATIONS)])
    results["Shuffled labels (mean)"] = perm.mean().to_dict()
    results["Shuffled labels (sd)"] = perm.std().to_dict()

    # Upper reference for the hit rate: always guessing the single biggest family
    biggest = Counter(f for fams in fam_sets for f in fams).most_common(1)[0][0]
    print(f"Hit rate if every song were called '{biggest}':",
          f"{np.mean([biggest in fams for fams in fam_sets]):.3f}")

    eval_table = pd.DataFrame(results).T.round(3)
    show(eval_table)
    eval_table.to_csv(FIG_DIR / f"genre_eval_k{k}.csv")

# %% Agreement with genre families across k (same tree, every cut)
if HAS_GENRES:
    rows = []
    for kk in K_RANGE:
        lab = fcluster(Z, t=kk, criterion="maxclust")
        rows.append({"k": kk, "silhouette": scores.get(kk, np.nan),
                     "ARI": adjusted_rand_score(y, lab),
                     "NMI": normalized_mutual_info_score(y, lab)})
    by_k = pd.DataFrame(rows).set_index("k")
    show(by_k.round(3))
    by_k.to_csv(FIG_DIR / "genre_agreement_by_k.csv")

    plt.figure(figsize=(8, 4))
    for col, m in [("silhouette", "o"), ("ARI", "s"), ("NMI", "^")]:
        plt.plot(by_k.index, by_k[col], marker=m, label=col)
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Score")
    plt.title("Cluster quality and agreement with genre families by k")
    plt.legend()
    finish_fig("genre_agreement_by_k")

# %% Which families end up in which cluster
if HAS_GENRES:
    # Composition: share of each cluster's songs by primary family
    comp = pd.crosstab(df["cluster"], df["primary_family"], normalize="index")
    comp = comp[[f for f in FAMILY_ORDER if f in comp.columns]]
    plt.figure(figsize=(13, max(3, 0.6 * k + 2)))
    sns.heatmap(comp, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False)
    plt.title("Cluster composition by primary genre family (rows sum to 1)")
    plt.ylabel("Cluster")
    plt.xlabel("")
    finish_fig(f"cluster_composition_k{k}")

    # Lift: how over-represented each family is in a cluster vs the whole sample
    # (multi-label: a song counts toward every family it is tagged with).
    member = pd.DataFrame([{f: (f in fams) for f in FAMILY_ORDER} for fams in fam_sets])
    member = member.loc[:, member.sum() >= 50]   # tiny families give noisy ratios
    lift = member.groupby(df["cluster"]).mean() / member.mean()
    plt.figure(figsize=(13, max(3, 0.6 * k + 2)))
    sns.heatmap(np.log2(lift.clip(lower=1 / 16)), annot=lift.round(1), fmt="",
                cmap="RdBu_r", center=0, vmin=-3, vmax=3,
                cbar_kws={"label": "log2 lift"})
    plt.title("Genre-family lift per cluster (1.0 = same as overall; >1 over-represented)")
    plt.ylabel("Cluster")
    plt.xlabel("")
    finish_fig(f"cluster_lift_k{k}")

# %% [markdown]
# ## 2D genre map: which genre families sound alike?
# PCA is a poor map for this question: its PC2 is almost entirely key (key_sin /
# key_cos), and genre families do not differ in key, so they pile up on one axis.
# Linear discriminant analysis (LDA) instead picks the two directions that best
# separate the families relative to their spread. Each family's average song is a
# dot, the ellipse covers about 1 standard deviation of its songs, and arrows show
# how strongly each feature correlates with the two axes. LDA uses the labels, so
# this is a view of the genres, not of the clusters; the dendrogram after it checks
# closeness in the full feature space without any projection.

# %% Genre map (LDA of genre families)
if HAS_GENRES:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    MIN_FAMILY = 50            # families with fewer songs are too noisy to place
    fams_to_plot = [f for f in FAMILY_ORDER
                    if f != "Other" and (df["primary_family"] == f).sum() >= MIN_FAMILY]
    mask = df["primary_family"].isin(fams_to_plot).values
    lda = LinearDiscriminantAnalysis(n_components=2).fit(X_scaled[mask], y[mask])
    ld = lda.transform(X_scaled)
    palette = dict(zip(fams_to_plot, sns.color_palette("tab10", len(fams_to_plot))))

    # View: central 98% of songs on each axis, so a few outliers don't squash the map
    lo, hi = np.percentile(ld[mask], [1, 99], axis=0)
    pad = 0.08 * (hi - lo)
    xlim, ylim = (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.scatter(ld[mask, 0], ld[mask, 1], s=4, c="0.85", alpha=0.5, linewidths=0)

    # Arrows: correlation of each feature with each LDA axis (drawn first, under the dots)
    corr = np.array([[np.corrcoef(X_scaled[mask, j], ld[mask, a])[0, 1] for a in (0, 1)]
                     for j in range(X_scaled.shape[1])])
    scale = 0.85 * min(abs(xlim[0]), xlim[1], abs(ylim[0]), ylim[1])
    for name, (cx_, cy_) in zip(feature_names, corr):
        if np.hypot(cx_, cy_) < 0.3:   # skip features that barely move the map
            continue
        ax.annotate("", xy=(cx_ * scale, cy_ * scale), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="0.55", lw=1.2), zorder=2)
        ax.text(cx_ * scale * 1.08, cy_ * scale * 1.08, name, color="0.45",
                fontsize=9, style="italic", ha="center", va="center", zorder=2)

    centers = {}
    for fam in fams_to_plot:
        pts = ld[df["primary_family"].values == fam]
        cx, cy = pts.mean(axis=0)
        centers[fam] = (cx, cy, len(pts))
        vals, vecs = np.linalg.eigh(np.cov(pts.T))
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse((cx, cy), 2 * np.sqrt(vals[1]), 2 * np.sqrt(vals[0]),
                             angle=angle, facecolor=palette[fam], alpha=0.12,
                             edgecolor=palette[fam], lw=1.5, zorder=3))
        ax.scatter(cx, cy, s=140, color=palette[fam], edgecolor="black", zorder=4)

    # Spread labels apart: nudge overlapping labels up/down, linked to their dot
    w = 0.22 * (xlim[1] - xlim[0])          # rough label width in data units
    h = 0.045 * (ylim[1] - ylim[0])         # rough label height
    pos = {f: [c[0], c[1] + 0.6 * h] for f, c in centers.items()}
    for _ in range(200):
        moved = False
        for a in fams_to_plot:
            for b in fams_to_plot:
                if a >= b:
                    continue
                dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
                if abs(dx) < w and abs(dy) < h:
                    push = (h - abs(dy)) / 2 + 1e-3
                    s = 1 if dy >= 0 else -1
                    pos[a][1] += s * push
                    pos[b][1] -= s * push
                    moved = True
        if not moved:
            break
    for fam, (cx, cy, n) in centers.items():
        ax.annotate(f"{fam} ({n})", (cx, cy), xytext=pos[fam], textcoords="data",
                    fontsize=10, weight="bold", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7),
                    arrowprops=dict(arrowstyle="-", color="0.3", lw=0.8))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ev = lda.explained_variance_ratio_
    ax.set_xlabel(f"LD1 ({ev[0]:.0%} of between-family separation)")
    ax.set_ylabel(f"LD2 ({ev[1]:.0%} of between-family separation)")
    ax.set_title("Genre map: families placed to best separate them (LDA)")
    finish_fig("genre_map_lda")

# %% Distances between families in the full feature space
if HAS_GENRES:
    centroids = (pd.DataFrame(X_scaled, columns=feature_names)
                 .groupby(df["primary_family"].values).mean()
                 .loc[fams_to_plot])
    Zf = linkage(centroids.values, method="average")
    plt.figure(figsize=(9, 5))
    dendrogram(Zf, labels=centroids.index.tolist(), orientation="right",
               color_threshold=0)
    plt.title("Genre families by distance between average songs (all 11 features)")
    plt.xlabel("Euclidean distance between family centroids (scaled features)")
    finish_fig("genre_family_dendrogram")

    # Same comparison with key left out, to check how much key moves things
    no_key = [c for c in feature_names if not c.startswith("key_")]
    d_all = pdist(centroids.values)
    d_nokey = pdist(centroids[no_key].values)
    print("Correlation of family distances with vs without key:",
          f"{np.corrcoef(d_all, d_nokey)[0, 1]:.3f}")

# %% [markdown]
# ## Changes over time (by decade)
# Uses the release year (first 4 characters of release_date). Things to keep in
# mind when reading these plots:
#   * The sample is not balanced over time: older decades are mostly Classical,
#     and some families have few or no songs before 2000.
#   * For Classical, release_date is the recording / reissue date, not when the
#     piece was written.
#   * The last decade may be partial; its label shows the years actually present.
# A family is drawn in a decade only if it has at least MIN_PER_DECADE songs there.

# %% Decade setup
DATE_COL = "release_date"
DECADE_START = 1990
MIN_PER_DECADE = 20
N_BOOTSTRAP = 200            # resamples for the uncertainty bands on distances
GENRE_PAIRS = [              # pairs whose distance is tracked over time
    ("Pop", "R&B / Soul"),
    ("Pop", "Electronic"),
    ("Pop", "Hip-hop / Rap"),
    ("Pop", "Rock / Metal"),
    ("Rock / Metal", "Country / Folk"),
    ("Electronic", "Hip-hop / Rap"),
]

HAS_DATES = HAS_GENRES and DATE_COL in df.columns
if HAS_DATES:
    df["year"] = pd.to_numeric(df[DATE_COL].astype(str).str[:4], errors="coerce")
    df["decade"] = (df["year"] // 10 * 10).astype("Int64")
    dec_mask = (df["decade"] >= DECADE_START).fillna(False).values
    decades = sorted(df.loc[dec_mask, "decade"].unique())

    def decade_label(d):
        yrs = df.loc[df["decade"] == d, "year"]
        lo, hi = int(yrs.min()), int(yrs.max())
        if hi - lo >= 5:
            return f"{d}s"
        return f"{lo} only" if lo == hi else f"{lo}–{hi}"

    dec_labels = {d: decade_label(d) for d in decades}
    counts = pd.crosstab(df.loc[dec_mask, "primary_family"], df.loc[dec_mask, "decade"])
    print("Songs per family and decade:")
    print(counts.to_string())

    fam_values = df["primary_family"].values
    dec_values = df["decade"].fillna(-1).astype(int).values

    def ellipse_for(ax, pts, color, alpha=0.12):
        vals, vecs = np.linalg.eigh(np.cov(pts.T))
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse(pts.mean(axis=0), 2 * np.sqrt(vals[1]), 2 * np.sqrt(vals[0]),
                             angle=angle, facecolor=color, alpha=alpha,
                             edgecolor=color, lw=1.2, zorder=3))
    def spread_labels(points, w, h, iters=200):
        """Nudge label positions apart vertically so boxes of size w x h don't overlap.
        points: {name: (x, y)} -> {name: [x, y]}"""
        pos = {n: [x, y] for n, (x, y) in points.items()}
        names = list(pos)
        for _ in range(iters):
            moved = False
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
                    if abs(dx) < w and abs(dy) < h:
                        push = (h - abs(dy)) / 2 + 1e-3
                        sgn = 1 if dy >= 0 else -1
                        pos[a][1] += sgn * push
                        pos[b][1] -= sgn * push
                        moved = True
            if not moved:
                break
        return pos
else:
    print("No genre or release-date column; skipping the decade analysis.")

# %% Genre map per decade (same LDA axes for every panel, so panels are comparable)
if HAS_DATES:
    ncols = 3
    nrows = int(np.ceil((len(decades) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5.2 * nrows),
                             sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, d in zip(axes, decades):
        in_dec = dec_values == d
        ax.scatter(ld[mask, 0], ld[mask, 1], s=2, c="0.93", linewidths=0)
        ax.scatter(ld[in_dec & mask, 0], ld[in_dec & mask, 1], s=3, c="0.7", linewidths=0)
        for fam in fams_to_plot:
            sel = in_dec & (fam_values == fam)
            if sel.sum() < MIN_PER_DECADE:
                continue
            pts = ld[sel]
            ellipse_for(ax, pts, palette[fam])
            ax.scatter(*pts.mean(axis=0), s=90, color=palette[fam], edgecolor="black", zorder=4)
        ax.set_title(f"{dec_labels[d]}  (n = {int((in_dec & mask).sum())})")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    # Last free panel holds the legend
    legend_ax = axes[len(decades)]
    legend_ax.axis("off")
    for fam in fams_to_plot:
        legend_ax.scatter([], [], s=90, color=palette[fam], edgecolor="black", label=fam)
    legend_ax.legend(loc="center", frameon=False, fontsize=11,
                     title=f"Genre family\n(shown if ≥ {MIN_PER_DECADE} songs in a decade)")
    for ax in axes[len(decades) + 1:]:
        ax.axis("off")
    fig.supxlabel("LD1")
    fig.supylabel("LD2")
    fig.suptitle("Genre map by decade (LDA axes fitted once on all songs)", fontsize=14)
    plt.tight_layout()
    finish_fig("genre_map_by_decade")

# %% Genre trajectories: where each family's average song moved, decade by decade
if HAS_DATES:
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.scatter(ld[mask, 0], ld[mask, 1], s=3, c="0.9", linewidths=0)
    for name, (cx_, cy_) in zip(feature_names, corr):
        if np.hypot(cx_, cy_) < 0.3:
            continue
        ax.annotate("", xy=(cx_ * scale, cy_ * scale), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="0.7", lw=1), zorder=1)
        ax.text(cx_ * scale * 1.08, cy_ * scale * 1.08, name, color="0.55",
                fontsize=9, style="italic", ha="center", va="center")
    ends = {}
    for fam in fams_to_plot:
        path = []
        for d in decades:
            sel = (dec_values == d) & (fam_values == fam)
            if sel.sum() >= MIN_PER_DECADE:
                path.append((d, *ld[sel].mean(axis=0)))
        if not path:
            continue
        path = np.array(path, dtype=float)
        ax.plot(path[:, 1], path[:, 2], "-", color=palette[fam], lw=2, zorder=3)
        ax.scatter(path[:, 1], path[:, 2], s=np.linspace(30, 110, len(path)),
                   color=palette[fam], edgecolor="black", zorder=4)
        for i in range(len(path) - 1):   # arrowhead on each step
            ax.annotate("", xy=path[i + 1, 1:], xytext=path[i, 1:],
                        arrowprops=dict(arrowstyle="-|>", color=palette[fam], lw=2),
                        zorder=3)
        # Decade tags at the start and end of each path only, to keep it readable
        for j in sorted({0, len(path) - 1}):
            ax.annotate(f"'{int(path[j, 0]) % 100:02d}", path[j, 1:], xytext=(0, -12),
                        textcoords="offset points", fontsize=8, ha="center",
                        color="0.25", zorder=5)
        ends[fam] = (path[-1, 1], path[-1, 2])

    w = 0.2 * (xlim[1] - xlim[0])
    h = 0.04 * (ylim[1] - ylim[0])
    label_pos = spread_labels({f: (x, y + 0.9 * h) for f, (x, y) in ends.items()}, w, h)
    for fam, (x, y) in ends.items():
        ax.annotate(fam, (x, y), xytext=label_pos[fam], textcoords="data",
                    fontsize=10, weight="bold", color="0.15", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
                    arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("LD1")
    ax.set_ylabel("LD2")
    ax.set_title(f"How each genre family's average song moved, {decades[0]}s onward\n"
                 f"(path runs small dot → large dot; tags mark first and last decade with ≥ {MIN_PER_DECADE} songs)")
    finish_fig("genre_trajectories")

# %% Audio-feature trends by decade
# Two lines per feature: all songs, and all songs except Classical and Ambient.
# If the lines disagree, the change is mostly a shift in which genres are in the
# sample, not a change in how music sounds.
if HAS_DATES:
    trend_feats = ["danceability", "energy", "loudness", "speechiness",
                   "acousticness", "instrumentalness", "valence", "tempo"]
    excl = ~np.isin(fam_values, ["Classical", "Ambient / New age"])
    groups = {"All songs": dec_mask, "Excluding Classical & Ambient": dec_mask & excl}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    for ax, feat in zip(axes.ravel(), trend_feats):
        for (label, gmask), color in zip(groups.items(), ["#2F5FC4", "#D2581F"]):
            stats = (df.loc[gmask].groupby("decade")[feat]
                     .agg(["mean", "sem", "count"]).reindex(decades))
            xs = np.arange(len(decades))
            ax.errorbar(xs, stats["mean"], yerr=1.96 * stats["sem"], marker="o",
                        capsize=3, color=color, label=label)
        ax.set_title(feat)
        ax.set_xticks(np.arange(len(decades)))
        ax.set_xticklabels([dec_labels[d].split(" ")[0] for d in decades])
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Average audio features by decade (error bars: 95% CI)", fontsize=14)
    plt.tight_layout()
    finish_fig("feature_trends_by_decade")

# %% What the sample is made of, decade by decade
if HAS_DATES:
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    # Families too small for the genre map are lumped together so colours stay distinct
    mix_fam = df.loc[dec_mask, "primary_family"].where(
        df.loc[dec_mask, "primary_family"].isin(fams_to_plot), "Other / small families")
    fam_mix = pd.crosstab(df.loc[dec_mask, "decade"], mix_fam, normalize="index")
    fam_mix = fam_mix[[f for f in fams_to_plot + ["Other / small families"]
                       if f in fam_mix.columns]]
    fam_colors = [palette.get(f, "#E4E4E4") for f in fam_mix.columns]
    fam_mix.index = [dec_labels[d] for d in fam_mix.index]
    fam_mix.plot(kind="bar", stacked=True, ax=axes[0], color=fam_colors, width=0.8, rot=0)
    axes[0].set_title("Genre-family mix by decade")
    axes[0].set_ylabel("Share of songs")
    axes[0].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    cl_mix = pd.crosstab(df.loc[dec_mask, "decade"], df.loc[dec_mask, "cluster"],
                         normalize="index")
    cl_mix.index = [dec_labels[d] for d in cl_mix.index]
    cl_mix.plot(kind="bar", stacked=True, ax=axes[1], colormap="tab10", width=0.8, rot=0)
    axes[1].set_title(f"Cluster mix by decade (k = {k})")
    axes[1].set_ylabel("Share of songs")
    axes[1].legend(title="Cluster", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    finish_fig(f"mix_by_decade_k{k}")

# %% Are genres drifting closer together? Pairwise distance over time
# Distance between two families' average songs in each decade, in the scaled
# feature space without key (key does not separate genres). The band is a 95%
# bootstrap interval, resampling songs within each family and decade. Distances
# can't go below 0, so with few songs the interval leans upward and the point can
# sit near its lower edge; read small-n decades (e.g. Pop in the 1990s) loosely.
if HAS_DATES:
    no_key_idx = [i for i, c in enumerate(feature_names) if not c.startswith("key_")]
    Xnk = X_scaled[:, no_key_idx]
    rng = np.random.RandomState(RANDOM_STATE)
    rows = []
    for a, b in GENRE_PAIRS:
        for d in decades:
            ia = np.where((dec_values == d) & (fam_values == a))[0]
            ib = np.where((dec_values == d) & (fam_values == b))[0]
            if len(ia) < MIN_PER_DECADE or len(ib) < MIN_PER_DECADE:
                continue
            dist = np.linalg.norm(Xnk[ia].mean(0) - Xnk[ib].mean(0))
            boot = [np.linalg.norm(Xnk[rng.choice(ia, len(ia))].mean(0)
                                   - Xnk[rng.choice(ib, len(ib))].mean(0))
                    for _ in range(N_BOOTSTRAP)]
            rows.append({"pair": f"{a} – {b}", "decade": d, "distance": dist,
                         "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
                         "n_a": len(ia), "n_b": len(ib)})
    pair_dist = pd.DataFrame(rows)
    if len(pair_dist):
        pair_dist.round(3).to_csv(FIG_DIR / "genre_pair_distance_by_decade.csv", index=False)
        fig, ax = plt.subplots(figsize=(11, 6))
        xs_map = {d: i for i, d in enumerate(decades)}
        for pair, g in pair_dist.groupby("pair", sort=False):
            xs = g["decade"].map(xs_map)
            line, = ax.plot(xs, g["distance"], marker="o", lw=2, label=pair)
            ax.fill_between(xs, g["lo"], g["hi"], color=line.get_color(), alpha=0.15)
        ax.set_xticks(range(len(decades)))
        ax.set_xticklabels([dec_labels[d] for d in decades])
        ax.set_ylabel("Distance between average songs (scaled features, no key)")
        ax.set_title("Genre pairs: closer together or further apart over time?\n"
                     f"(shaded: 95% bootstrap interval; a decade needs ≥ {MIN_PER_DECADE} "
                     "songs per family)")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
        plt.tight_layout()
        finish_fig("genre_pair_distance_by_decade")
    else:
        print("No genre pair has enough songs in two or more decades to plot.")

# %% Sample songs per cluster (add name/artist columns if you have them)
name_cols = [c for c in ["track_name", "name", "title", "artist", "artists"] if c in df.columns]
for c in sorted(df["cluster"].unique()):
    print(f"\n=== Cluster {c}: {cluster_labels[c]} ===")
    sample = df[df["cluster"] == c].head(5)
    extra = ["primary_family"] if HAS_GENRES else []
    print(sample[name_cols + extra + ["danceability", "energy", "valence", "tempo"]].to_string(index=False)
          if name_cols else sample[FEATURES].to_string(index=False))


# %% Save results
out = df.copy()
for col in ["genres", "families"]:
    if col in out.columns:
        out[col] = out[col].apply("; ".join)
out.to_csv("songs_with_clusters.csv", index=False)
print("Saved songs_with_clusters.csv")

# %% Genre makeup of the data
# Left: each song counted once, under its main genre family.
# Right: share of songs tagged with each family at all (a song can count in several,
# so these bars add up to more than 100%).
# Also saves a transparent copy for slides.
if HAS_GENRES:
    n_songs = len(df)
    main_counts = df["primary_family"].value_counts()
    any_counts = pd.Series(Counter(f for fams in df["families"] for f in fams))
    order = main_counts.index.tolist() + [f for f in any_counts.index if f not in main_counts.index]
    main_counts = main_counts.reindex(order, fill_value=0)
    any_counts = any_counts.reindex(order, fill_value=0)

    bar_color = "#2F5FC4"
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.45 * len(order) + 2), sharey=True, sharex=True)
    for ax, counts, title in [
        (axes[0], main_counts, "Main genre family (each song counted once)"),
        (axes[1], any_counts, "Songs tagged with each family (any tag)"),
    ]:
        share = counts / n_songs
        ax.barh(order, share, color=bar_color)
        for i, (c, s) in enumerate(zip(counts, share)):
            ax.text(s + 0.005, i, f"{s:.1%}  ({c:,})" if s < 0.01 else f"{s:.0%}  ({c:,})", va="center", fontsize=10)
        ax.set_title(title)
        ax.set_xlabel("Share of songs")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0, any_counts.max() / n_songs * 1.3)
    axes[0].invert_yaxis()   # largest family on top
    fig.suptitle(f"Genre makeup of the clustered sample ({n_songs:,} songs)", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "genre_makeup_transparent.png", dpi=200, transparent=True,
                bbox_inches="tight")
    finish_fig("genre_makeup")

    makeup = pd.DataFrame({"main_family_songs": main_counts,
                           "main_family_share": (main_counts / n_songs).round(3),
                           "tagged_songs": any_counts,
                           "tagged_share": (any_counts / n_songs).round(3)})
    makeup.to_csv(FIG_DIR / "genre_makeup.csv")
    show(makeup)

# %% Genre makeup of the data
# Each song counted once, under its main genre family.
# Also saves a transparent copy for slides.
if HAS_GENRES:
    n_songs = len(df)
    main_counts = df["primary_family"].value_counts()
    share = main_counts / n_songs

    fig, ax = plt.subplots(figsize=(9, 0.45 * len(main_counts) + 1.5))
    ax.barh(main_counts.index, share, color="#2F5FC4")
    for i, (c, s) in enumerate(zip(main_counts, share)):
        label = f"{s:.1%}  ({c:,})" if s < 0.01 else f"{s:.0%}  ({c:,})"
        ax.text(s + 0.005, i, label, va="center", fontsize=10)
    ax.invert_yaxis()   # largest family on top
    ax.set_xlim(0, share.max() * 1.25)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of songs")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Genre makeup of the clustered sample ({n_songs:,} songs, main genre family)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "genre_makeup_transparent.png", dpi=200, transparent=True,
                bbox_inches="tight")
    finish_fig("genre_makeup")

    makeup = pd.DataFrame({"songs": main_counts, "share": share.round(3)})
    makeup.to_csv(FIG_DIR / "genre_makeup.csv")
    show(makeup)
