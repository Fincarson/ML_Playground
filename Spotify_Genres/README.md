# Spotify Genres: Classifying Music from Audio Features

**Status:** complete. Start from the template, or read the solution.
**Tools:** Python, pandas, NumPy, SciPy, scikit-learn, matplotlib.

## Downloads

| File | Link |
|---|:---:|
| Template (`Template.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Spotify_Genres/Template.ipynb) |
| Solution (`Solution.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Spotify_Genres/Solution.ipynb) |
| Dataset (`tracks.csv`, ~20 MB) | [`Download`](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv), [`Dataset`](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) |

<br>

## What it is

Can a model tell the genre of a song from 13 audio features? This project compares four families of classic classifiers on the same protocol, and looks at *why* each one fails where it does.

[Template.ipynb](Template.ipynb) loads the data and builds the subset. [Solution.ipynb](Solution.ipynb) is my version, with all outputs saved. It follows on from [Spotify Tracks](../Spotify_Tracks/), which explores and cleans the same catalog.

<br>

## The data

The notebook builds a cleaned subset of 5,300 tracks from 20 genres. The sizes have a long tail on purpose, from 700 techno tracks down to 50 salsa tracks, so a model can score a decent accuracy while ignoring the rare genres. That is why **macro-F1**, which weighs every genre the same, is the main score here.

<br>

## Steps

**1. Evaluation protocol**
- Hold out a stratified test set and don't touch it until the end. Use stratified 5-fold cross-validation for every choice.
- Keep preprocessing inside the folds, so nothing leaks.
- Measure trivial baselines: always the biggest genre, and random guessing.

**2. k-nearest neighbors**
- Look at the neighbors behind a few wrong predictions. How many mistakes are ties?
- Scan k, and compare the best k by accuracy with the best k by macro-F1.
- Add pure-noise columns and watch the neighbors change.

**3. Naive Bayes**
- Split one prediction into the contribution of each feature.
- Explain why standardizing changes a model that treats features separately, and tune `var_smoothing`.
- Test the two assumptions (Gaussian, independent), and check whether its confidence can be trusted.

**4. Trees and ensembles**
- Read a depth-3 tree, then grow and prune.
- Compare one tree with bagging and a random forest, and measure how much the trees disagree.

**5. Support vector machines**
- Tune C and γ of an RBF kernel. Which genres turn almost entirely into support vectors?

**6. Beyond accuracy**
- Compare the families, then open the test set once.
- Build a hip-hop detector, and pick a threshold that should find 80% of the hip-hop tracks.

<br>

## What I found

| Model (cross-validated) | Accuracy | Macro-F1 |
|---|:---:|:---:|
| Always techno | 0.132 | 0.012 |
| k-NN (k = 7) | 0.456 | 0.353 |
| Naive Bayes (`var_smoothing` = 0.1) | 0.442 | 0.357 |
| SVM (C = 100, γ = 0.01) | 0.510 | 0.411 |
| **Random forest (200 trees)** | **0.556** | **0.460** |

- **On the test set** the random forest gets 0.558 accuracy and 0.456 macro-F1, close to its cross-validated scores.
- **Some genres are easy, some are not.** Comedy (F1 0.92) and sleep (0.88) stand out by sound alone. Grunge (0.13), opera (0.11) and salsa (0.17) are mostly missed.
- **Irrelevant features hurt k-NN fast.** With 5 noise columns only 25% of the original neighbors remain.
- **Naive Bayes is overconfident.** It is right 44% of the time and claims 59% on average, and repeating a feature makes it worse.
- **The default threshold is a bad detector.** At 0.5 the forest finds 9 of 60 hip-hop tracks. With a threshold chosen on the training folds it finds 49 of 60, at the cost of 123 false alarms.

<br>

## How to run

### Option 1: Google Colab

1. Open the [template](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Spotify_Genres/Template.ipynb) or the [solution](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Spotify_Genres/Solution.ipynb) in Colab.
2. Choose **Runtime → Run all**. The data downloads automatically.

No GPU is needed. The full solution takes roughly 10 to 30 minutes.

### Option 2: Your own device

```bash
git clone https://github.com/Fincarson/ML_Playground.git
cd ML_Playground/Spotify_Genres
pip install numpy pandas scipy matplotlib scikit-learn jupyter
jupyter notebook Template.ipynb
```

`tracks.csv` is downloaded on first run and is not committed.

<br>

## Credits and license

Data: [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) by maharshipandya on Hugging Face, released under the BSD license. All credit for the data belongs to its author.
