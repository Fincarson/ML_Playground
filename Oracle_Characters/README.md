# Oracle Characters: Neural Networks on Ancient Chinese Script

**Status:** complete. Start from the template, or read the solution.
**Tools:** Python, PyTorch, NumPy, SciPy, scikit-learn, matplotlib.

## Downloads

| File | Link |
|---|:---:|
| Template (`Template.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Oracle_Characters/Template.ipynb) |
| Solution (`Solution.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Oracle_Characters/Solution.ipynb) |
| Dataset (Oracle-MNIST, ~15 MB) | [`Dataset`](https://github.com/wm-bupt/oracle-mnist) |

<br>

## What it is

Oracle bone script is the oldest known form of Chinese writing, carved about 3,000 years ago. This project trains fully connected networks to read ten of its characters, and changes one thing at a time (activation, loss, depth, batch size, optimizer, preprocessing, weight decay) to see what each choice really does.

[Template.ipynb](Template.ipynb) loads the data. [Solution.ipynb](Solution.ipynb) is my version, with all outputs saved.

<br>

## The data

28 × 28 grayscale scans from Oracle-MNIST, with cracks, stains and very different writing styles. The notebook draws an imbalanced subset of 5,200 images from the training set: 1,100 of the most common character (big 大) down to 80 of the rarest (wood 木). The three rarest characters are tracked separately, because accuracy hides them.

<br>

## Steps

**0. Protocol**
- Split into fit, validation and test sets, all stratified. Only open the test set at the end.

**1. Activation and loss**
- Compare ReLU, sigmoid and no activation. Work out precision, recall and F1 by hand from a confusion matrix.
- Compare cross-entropy with squared error, and look at the gradient when the network is confidently wrong.

**2. Depth**
- Compare one wide hidden layer with ten narrow ones at the same number of parameters. Is the gap bigger than the luck of the validation set?
- Measure the gradient of every layer in a deep sigmoid network, with and without batch normalization.

**3. Training**
- Compare batch sizes 8 and 512, and plain SGD with Adam, by epochs, by updates and by time.

**4. Inputs and regularization**
- Design a preprocessing for these scans, then test its steps one by one.
- Tune the weight decay, train the final network, and evaluate it once on the test set.

<br>

## What I found

- **Accuracy hides the rare characters.** The final network reaches 68% accuracy on the test set, but it finds only 3 of 16 *wood*, 5 of 28 *time* and 16 of 46 *arrow*. Its macro-F1 is 0.56.
- **The validation score was too kind.** It promised a macro-F1 of 0.64. Seven settings were compared on a validation set with only 13 *wood* images, so the best one was partly lucky.
- **Wide beats deep here.** At about 400,000 parameters each, one hidden layer of 512 gets a macro-F1 of 0.627 and ten layers of 172 get 0.498. The gap holds up under bootstrap resampling.
- **Batch normalization rescues deep sigmoid networks.** Without it the first layer's gradient starts around 10⁻⁹ and the network never learns. With it the gradient starts around 1.
- **Small batches do more with the same epochs.** After 30 epochs of plain SGD, batch size 8 reaches 0.643 and batch size 512 only 0.346, because it made 60 times fewer updates.
- **My own preprocessing made things worse.** Centering the characters dropped the score from 0.63 to 0.56, and simply dividing by 255 won.

<br>

## How to run

### Option 1: Google Colab

1. Open the [template](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Oracle_Characters/Template.ipynb) or the [solution](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Oracle_Characters/Solution.ipynb) in Colab.
2. Choose **Runtime → Run all**. The data downloads automatically.

No GPU is needed.

### Option 2: Your own device

```bash
git clone https://github.com/Fincarson/ML_Playground.git
cd ML_Playground/Oracle_Characters
pip install numpy scipy matplotlib scikit-learn torch jupyter
jupyter notebook Template.ipynb
```

The data is downloaded to `data/` on first run and is not committed.

<br>

## Credits and license

Data: [Oracle-MNIST](https://github.com/wm-bupt/oracle-mnist), released under the Apache License 2.0. All credit for the data belongs to its authors:

> Mei Wang and Weihong Deng. *A dataset of oracle characters for benchmarking machine learning algorithms.* Scientific Data 11, 87 (2024). [doi.org/10.1038/s41597-024-02933-w](https://doi.org/10.1038/s41597-024-02933-w)
