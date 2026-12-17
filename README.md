# Handwritten digit recognition in MATLAB

**Bryan Karimi** · MATH 497 · California State University, Fullerton · Dr. Brubaker

This project builds a neural network from scratch to recognize a single handwritten digit from 0 through 9. The MATLAB script implements the forward pass, backpropagation and stochastic gradient descent directly with matrix operations. The included trained network lets you try a prediction immediately.

## Mathematical Background and Research Report

This project began with a mathematical investigation of neural
network construction inspired by Gilbert Strang's article,
*The Functions of Deep Learning*.

The accompanying report develops three numerical examples of
neural network construction from the ground up, exploring:

- Matrix transformations and network architecture
- Rectified Linear Unit (ReLU) activation functions
- Piecewise linear functions
- Forward propagation
- Loss functions
- Backpropagation and the chain rule
- Stochastic gradient descent (SGD)

The mathematical concepts developed in this report form the
foundation of the MATLAB implementation presented in this repository.

📄 [View the Full Mathematical Report](./Neural_Net_Construction.pdf)

## Try the network

Use MATLAB R2024b (the development version) or a compatible release with the image functions used by the script, including `imresize`. The code uses local functions within a script and does not call Deep Learning Toolbox.

1. Download and extract the repository or clone it with Git.
2. Open the project folder in MATLAB. Keep `trainedDigitNetwork_40x3.mat` beside `Neural_Network_Construction_40x3.m`.
3. Run the following in the Command Window.

```matlab
Neural_Network_Construction_40x3
```

4. Enter `identify` and select [seven.png](seven.png). The expected prediction for the supplied weights is **7**.
5. Try your own PNG, JPEG, BMP or TIFF image. Use one digit with a plain background. The program always chooses one of the ten digits, even for an ambiguous image.

## How a prediction works

The script converts the image to grayscale and reverses the brightness if the background is light. For custom images that are not already 28 × 28, it crops the digit, scales its longest side to 20 pixels, normalizes its brightness and centers it on a black canvas. MATLAB then stacks the pixel columns into a vector.

| Stage | Size | Purpose |
| --- | ---: | --- |
| Input | 784 | One grayscale value for each pixel |
| Hidden layers | 40 each, 3 layers | Combine input features and set negative activations to zero with ReLU |
| Output | 10 | One score per digit, ordered from 0 to 9 |

The model contains **35,080 trainable parameters**. Each hidden layer computes `max(0, A{layer}*h + b{layer})`. The output is `C*h`. The largest score determines the prediction. These scores are not probabilities.

## Research results

The project compared six training mixtures, each starting from the same MNIST-trained network. Model D used an equal chance of selecting either dataset at each of 500,000 additional training steps.

| Evaluation set | Starting network | Model D |
| --- | ---: | ---: |
| MNIST, 10,000 images | 97.41% | 97.03% |
| Bitmap validation, 3,040 images | 78.91% | 94.28% |
| Personal handwriting, 50 images | 88% | 86% |

Bitmap errors fell from 641 to 174. On the small personal set, the difference was one fewer correct prediction. These are recorded experiment results. The evaluation sets informed model selection, so performance on new writers remains an open question. The included script runs predictions and continues training. It does not reproduce the six-way experiment.

## Continue training

**Work in a separate copy of the project outside the repository.** Training replaces the MAT file and stores the processed training images in it. Keep the original weights for comparison and avoid committing the enlarged file or any datasets.

1. Run the script and enter `train`. Enter the number of additional steps.
2. On the first training run, select the **60,000 MNIST training images** and then the **15,200 Bitmap images**. Both collections must be extracted as image files with each image directly inside a folder named for its digit, such as `training/7/example.png`. Raw MNIST IDX files require conversion first.
3. The program recreates the Bitmap split using seed 497 and the sorted file list. It reserves 3,040 images for validation. Reproducing the original split requires the same images and ordering.
4. Each update randomly selects one dataset and one image. The script augments 75% of samples on average, varying rotation, size, slant, position, bending, stroke width, brightness, contrast and noise. It minimizes half the sum of squared errors using a learning rate of 0.001.
5. After a successful run, later sessions reuse the saved training arrays. To return to the original model, restore the distributed MAT file in your working copy.

The [Bitmap Numbers Dataset](https://github.com/KentoNishi/Bitmap-Numbers-Dataset) and MNIST training images are separate downloads. Neither collection is bundled here.

## Files

- `Neural_Network_Construction_40x3.m` contains the MATLAB program.
- `trainedDigitNetwork_40x3.mat` contains only `A`, `b`, `C` and `numHiddenLayers`.
- `seven.png` is a synthetic 28 × 28 test image.
