# Oracle Diffusion: Denoising and Generating Ancient Characters

**Status:** complete. Start from the template, or read the solution.
**Tools:** Python, PyTorch, NumPy, SciPy, matplotlib.

## Downloads

| File | Link |
|---|:---:|
| Template (`Template.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Oracle_Diffusion/Template.ipynb) |
| Solution (`Solution.ipynb`) | [`Download`](https://raw.githubusercontent.com/Fincarson/ML_Playground/main/Oracle_Diffusion/Solution.ipynb) |
| Dataset (Oracle-MNIST, ~15 MB) | [`Dataset`](https://github.com/wm-bupt/oracle-mnist) |

<br>

## What it is

A small diffusion model built step by step. It starts from networks that clean noisy images, turns the best one into a model that draws new oracle bone characters from pure noise, and then tries to repair damaged characters with it.

[Template.ipynb](Template.ipynb) loads the data. [Solution.ipynb](Solution.ipynb) is my version, with all outputs saved. It follows on from [Oracle Characters](../Oracle_Characters/), which classifies the same kind of images.

<br>

## The data

28 × 28 grayscale scans from Oracle-MNIST. The generative models train on 4,000 images (400 of each character), and 500 more are held out. The rest only trains a small classifier, the **judge**, which scores the generated images.

<br>

## Steps

**1. The forward process**
- Write the jump from a clean image to any noise level. At which step does a character disappear?

**2. Denoising autoencoders**
- Train a fully connected network, a convolutional encoder-decoder and a U-Net to remove noise, and compare them with PSNR and SSIM. What do the skip connections bring back?

**3. Noise level as an input**
- Embed the step t with sines and cosines, and train one U-Net for all noise levels.

**4. Diffusion**
- Predict the noise instead of the image, and add the label as a condition.
- Compare one-pass denoising with the step-by-step reverse process.
- Draw new characters, then score them with the judge and a Fréchet distance.

**5. Repair**
- Damage held-out images, cover the damage with noise, and let the model remove it. How much noise is the best trade-off?

<br>

## What I found

- **Skip connections bring back detail, but not by much here.** At noise level t = 200 the U-Net reaches a PSNR of 20.4 dB, the same network without skips 20.2 dB, and the fully connected network 19.1 dB with three times the parameters.
- **Knowing the noise level pays off away from that level.** At t = 500 the U-Net that is told the step gets 15.3 dB, and the one trained only on t = 200 gets 10.4 dB. At t = 200 itself, the specialist stays slightly ahead.
- **One pass is closer to the truth, step by step draws sharper characters.** On very noisy images the one-pass answer scores a higher PSNR (16.3 against 13.5 dB), because it averages over what the image could have been.
- **The model draws readable characters from pure noise.** The judge recognizes 79% of 200 generated images, against 89% of real test images. Moon is the weak spot, with only 5 of 20.
- **Repair works halfway.** Damage drops the judge from 94% to 31%. Adding noise up to t = 300 and removing it in one pass brings it back to 73%, with the correct label given to the model. More noise also erases the original character.

<br>

## How to run

### Option 1: Google Colab

1. Open the [template](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Oracle_Diffusion/Template.ipynb) or the [solution](https://colab.research.google.com/github/Fincarson/ML_Playground/blob/main/Oracle_Diffusion/Solution.ipynb) in Colab.
2. Choose **Runtime → Run all**. The data downloads automatically.

Choose a GPU runtime (**Runtime → Change runtime type**). On a CPU the solution takes around 40 minutes or more.

### Option 2: Your own device

```bash
git clone https://github.com/Fincarson/ML_Playground.git
cd ML_Playground/Oracle_Diffusion
pip install numpy scipy matplotlib torch jupyter
jupyter notebook Template.ipynb
```

The data is downloaded to `data/` on first run and is not committed.

<br>

## Credits and license

Data: [Oracle-MNIST](https://github.com/wm-bupt/oracle-mnist), released under the Apache License 2.0. All credit for the data belongs to its authors:

> Mei Wang and Weihong Deng. *A dataset of oracle characters for benchmarking machine learning algorithms.* Scientific Data 11, 87 (2024). [doi.org/10.1038/s41597-024-02933-w](https://doi.org/10.1038/s41597-024-02933-w)

Method papers: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020), [U-Net](https://arxiv.org/abs/1505.04597) (Ronneberger et al., 2015) and [SDEdit](https://arxiv.org/abs/2108.01073) (Meng et al., 2022).
