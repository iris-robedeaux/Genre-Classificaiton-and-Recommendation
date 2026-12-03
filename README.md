# Song Genre Clustering

Unsupervised hierarchical (Ward) clustering of 12,000 songs into genre-like groups using 10 Spotify audio features, checked against the songs' genre tags afterwards.

**Main findings**

- One split dominates: acoustic and calm vs loud and energetic songs.
- At k = 4, hip-hop and classical form their own clusters; rock, electronic, pop and country blend into one energetic cluster.
- Clusters agree with genre well above chance (hit rate 0.54 vs 0.38 for chance), but modestly (ARI 0.24): genres overlap in sound.
- Past k = 4, some clusters split on musical key rather than genre.
- From the 1990s to 2020, pop and electronic converged, hip-hop moved away from pop, and danceability and speechiness rose.

The genre tags are never used to build the clusters, only to evaluate them (plus one labelled visualization, the LDA genre map).

## Repository layout

```
song-genre-clustering/
├── README.md
├── LICENSE
├── requirements.txt          # pip dependencies
├── environment.yml           # conda environment
├── data/
│   └── Basic Clustering Figures for k=4 and k=8
│   └── Basic Clustering Figures for k=4 and k=8
│   └── └── Raw: Song data with track metadata
│   └── └── Processed: Song data with assigned clusters
├── src/
│   ├── song_genre_clustering.py   # full pipeline: clustering, evaluation, figures
│   └── compare_heidbreder.py      # comparison with prior supervised work
└── figures/                  # created by the script; every figure and results CSV
```

## Setup

Python 3.10 or newer.

With pip:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With conda:

```bash
conda env create -f environment.yml
conda activate song-genre-clustering
```

## Data

Place the dataset at `data/song_genres_copy.csv` (see [`data/README.md`](data/README.md)). It is about 50 MB, so it is not stored in this repository.

The CSV has one row per song per genre tag: 132,491 rows for 16,925 unique songs, with 1,809 distinct tags. The script collapses it to one row per song (keyed on `id`) and keeps every tag in a list. Without that step, the same song would be clustered several times.

## Running

Run from the repository root:

```bash
python src/song_genre_clustering.py
```

A full run takes under a minute on 12,000 songs. Set `SHOW_PLOTS = False` to skip plot windows and only save figures. The script is split into `# %%` cells, so it also runs cell by cell in VS Code or Jupyter.

To reproduce the comparison with prior work:

```bash
python src/compare_heidbreder.py data/song_genres_copy.csv
```

## Configuration

All settings are in one block at the top of `src/song_genre_clustering.py`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `CSV_PATH` | `./data/song_genres_copy.csv` | Input file |
| `MAX_SONGS` | `12000` | Songs sampled for clustering (memory grows with n²) |
| `LINKAGE_METHOD` | `"ward"` | `ward`, `average`, `complete` or `single` |
| `K_RANGE` | `range(2, 16)` | k values scored by silhouette and genre agreement |
| `N_CLUSTERS` | `4` | k used for the main analysis; `None` uses the best silhouette k |
| `RANDOM_STATE` | `24` | Seed for sampling, k-means, shuffles and bootstrap |
| `N_PERMUTATIONS` | `50` | Shuffles for the random-label baseline |
| `DECADE_START` | `1990` | First decade in the time analysis |
| `MIN_PER_DECADE` | `20` | Songs a genre needs in a decade to be plotted |
| `GENRE_PAIRS` | 6 pairs | Genre pairs whose distance is tracked over time |

## Method

1. **Clean:** coerce features to numbers, parse key text (`"C#"`, `"Db"`, `"5"`) to pitch class 0–11, collapse to one row per song, sample 12,000 songs.
2. **Encode:** key as sin/cos (it is cyclic), then standardize all 11 columns.
3. **Cluster:** Ward linkage; cophenetic correlation as a fit check; silhouette for k = 2–15.
4. **Profile:** z-scored cluster means, PCA scatter, clustermap.
5. **Evaluate against genre:** map the 1,809 tags to 13 broad families with keyword rules; score with ARI, NMI, homogeneity, completeness and a multi-label hit rate; compare with k-means at the same k and with shuffled cluster labels.
6. **Genre map:** LDA on genre families, plus a dendrogram of family centroids.
7. **Over time:** genre map per decade, family trajectories, pairwise genre distances with bootstrap intervals, feature trends with and without Classical/Ambient, and genre and cluster mix by decade.

## Results (k = 4, seed 24)

| Method | ARI | NMI | Hit rate |
| --- | --- | --- | --- |
| Ward (this project) | 0.24 | 0.28 | 0.54 |
| K-means, same k | 0.25 | 0.34 | 0.57 |
| Shuffled clusters | 0.00 | 0.00 | 0.38 |

Silhouette is highest at k = 2 (0.22); cophenetic correlation is 0.50.

| Cluster | Songs | Profile | Mostly |
| --- | --- | --- | --- |
| 1 | 2,234 | Acoustic, lower energy | Classical, Country/Folk |
| 2 | 3,771 | Instrumental, acoustic, slow | Classical, Ambient |
| 3 | 968 | Speechy, danceable | Hip-hop / Rap |
| 4 | 5,027 | Energetic, loud | Rock, Electronic, Country, Pop |

![Genre map](figures/genre_map_lda.png)

![Genre pair distances by decade](figures/genre_pair_distance_by_decade.png)

### Comparison with prior work

[GenreClassifier](https://github.com/EricHeidbreder/GenreClassifier) trained a supervised SVC on Spotify features from a similar Spotify scrape and reported 78.4% accuracy on 5 genres and 50.6% on 10. `compare_heidbreder.py` rebuilds that setup on this data:

| | 5 genres | 10 genres |
| --- | --- | --- |
| Their SVC (reported) | 78.4% | 50.6% |
| SVC on this data, balanced accuracy | 78.9% | 46.9% |
| Ward clustering, matched accuracy (no labels) | 58.6% | 34.7% |
| Chance | 20% | 10% |

## Limitations

- Structure is soft: silhouette stays below 0.25.
- Genre tags are usually assigned per artist and are multi-genre; the 13 families come from our own keyword rules.
- Key is 2 of 11 columns (about 18% of every distance) and causes some clusters to split on key rather than sound.
- The sample is unbalanced over time (Classical-heavy early decades), and 2020 is a single year.
- The script's automatic cluster names (`describe_cluster`) are unreliable; cluster names above come from the profiles and genre composition.

## License

MIT; see [LICENSE](LICENSE).
