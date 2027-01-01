# Spotify Tracks: Exploratory Analysis of a Music Catalog

**Status:** complete. Start from the template, or read the solution.
**Tools:** Python, pandas, NumPy, SciPy, scikit-learn, matplotlib.

## Downloads

| File | Link |
|---|:---:|
| Template (`Template.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Spotify_Tracks/Template.ipynb) |
| Solution (`Solution.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Spotify_Tracks/Solution.ipynb) |
| Dataset (`tracks.csv`, ~20 MB) | [`Download`](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv), [`Dataset`](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) |

The CSV has an unnamed index column that the notebook drops when loading (`index_col=0`).

<br>

## What it is

An exploratory analysis of the [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset): 114,000 track-genre listings with 20 columns (track metadata, genre, popularity, and audio features such as danceability, energy, and valence).

[Template.ipynb](Template.ipynb) only loads the data, so you can build the analysis yourself with the steps below. [Solution.ipynb](Solution.ipynb) is my version, with all outputs saved.

<br>

## Overview

Before building any model on this catalog, we want to know whether the data can be trusted and what it can actually predict. The project tries to answer four questions:

1. **Is the data reliable?** Are there missing or invalid values, duplicates, or fields that are easy to misread?
2. **What is the structure of the audio-feature space?** How many dimensions matter, and what do they mean?
3. **Which patterns are real, and which come from how the data was collected?** Do tracks and genres form meaningful groups?
4. **What can be predicted from audio features, and what cannot?** The two targets are `energy` and `popularity`.

The goal is not the highest accuracy. A weak result is a valid finding if the evidence for it is solid.

<br>

## The data

Each row is one track-genre listing. The same track can therefore appear in more than one row if it is listed under several genres, which affects deduplication, clustering, and train/test splitting.

| Columns | Type | Description |
|---|---|---|
| `track_id`, `artists`, `album_name`, `track_name` | String | Track identifiers and metadata |
| `track_genre` | String | The genre category associated with the track |
| `popularity` | Integer | A popularity score provided by the streaming platform (0~100) |
| `duration_ms` | Integer | Track duration in milliseconds |
| `explicit` | Boolean | Indicator for explicit lyrics |
| `danceability`, `energy`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence` | Float | Audio features automatically extracted from the track's audio |
| `loudness` | Float | Estimated loudness of the track |
| `tempo` | Float | Estimated tempo in BPM |
| `key`, `mode`, `time_signature` | Integer | Musical attributes stored as integer-coded values |

Not every field can be assumed to be measured correctly. Things to check:
- Missing values and zeros that cannot be real (`tempo`, `time_signature`, `duration_ms`).
- Repeated tracks across genres, and the same song under different `track_id`s.
- Integer-coded fields (`key`, `mode`, `time_signature`) that are categories, not quantities.
- `popularity` of 0, which may mean "no data" rather than "unpopular".

<br>

## Notes and limitations

- All analysis uses only the variables in this catalog: no external datasets, features, or information from other sources.
- Rows are track-genre listings, not unique tracks, so any split or count must account for repeated tracks.
- `popularity` is a platform score at one point in time, not a fixed property of a track.
- The goal is understanding, not the highest accuracy. A weak predictive result is a valid finding if it is demonstrated carefully.

<br>

## Steps

**0. Expectations first**
- Before looking at the data, write down two testable expectations, one suspected data-quality problem, and a predicted RMSE for each regression target.

**1. Audit and clean the data**
- Find at least four data-quality problems (missing values, zero `tempo` / `time_signature` / `duration_ms`, duplicates, multi-genre tracks, zero popularity).
- For each: evidence, why it matters, decision, trade-off.
- Rank them and write one reproducible cleaning step that produces the cleaned dataset.

**2. PCA**
- Decide how many components are enough, and state the criterion.
- Interpret the leading components from their loadings.
- Repeat without standardizing and explain the difference (variance of each feature).

**3. Clustering**
- Build one profile per genre and run hierarchical clustering: two distance measures × two linkages.
- Run k-means on tracks, choose k from at least two criteria (inertia, silhouette), and describe each cluster.
- Check the clusters are real: PCA projection, stability across seeds and subsamples, and a shuffled-data baseline.

**4. Regression** (`energy` from audio features; `popularity` from audio features plus `energy`)
- Split train/test by song so versions of the same track never land in both sets.
- Fit linear regression and compare held-out RMSE with a predict-the-mean baseline.
- Explain why one target is easier than the other.
- Add one non-audio feature (e.g. `track_genre`) for the harder target and measure its effect.
- Study regularization: Ridge over several orders of magnitude on correlated features, then a small-data, polynomial-feature setting where it matters.

**5. Wrap up**
- Compare the results with the expectations from step 0, and summarize the strengths and limits of this dataset for ML.

<br>

## What I found

- **The data needs cleaning first.** 24,259 rows repeat a `track_id`, 16,299 tracks sit in two or more genres, and 164 rows have an impossible zero in tempo, time signature or duration. 89,578 unique tracks remain after cleaning.
- **Five principal components** explain 80% of the variance of the nine audio features. Without standardizing, tempo alone takes 97%, only because of its units.
- **The clusters are stable but not sharply separated.** k-means with k = 7 gives almost the same groups with other seeds and subsamples (adjusted Rand index above 0.97), and a silhouette of 0.195 against 0.123 on shuffled data.
- **Energy is predictable, popularity is not.** Linear regression reaches R² = 0.78 for energy and 0.03 for popularity. Genre alone explains 33% of the variance in popularity.
- **Ridge only matters with little data.** It changes nothing on the full training set, but with 100 songs and polynomial features it cuts the test RMSE from 1.07 to 0.14.

<br>

## How to run

### Option 1: Google Colab

1. Open the [template](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Spotify_Tracks/Template.ipynb) or the [solution](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Spotify_Tracks/Solution.ipynb) in Colab. Or go to [colab.research.google.com](https://colab.research.google.com), choose **File → Open notebook → GitHub**, and paste the repo URL.
2. Choose **Runtime → Run all**. The libraries are preinstalled, and `tracks.csv` downloads automatically.

No GPU is needed.

### Option 2: Your own device

```bash
git clone https://github.com/Fincarson/ML_Playground.git
cd ML_Playground/Spotify_Tracks
pip install numpy pandas scipy matplotlib scikit-learn jupyter
jupyter notebook Template.ipynb
```

`tracks.csv` is downloaded on first run and is not committed.

<br>

## Credits and license

Data: [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) by maharshipandya on Hugging Face, released under the BSD license. All credit for the data belongs to its author.
