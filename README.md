# Machine Learning & Deep Learning Projects

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Lightning-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-validation-F7931E?logo=scikitlearn&logoColor=white)

Projects built during our university courses:

- **[Movie recommender](#movie-recommender)**: four approaches to the same rating prediction problem, with the
  learning algorithms implemented from scratch.
- **[Face analysis](#face-analysis)**: a face detector and two attribute classifiers in PyTorch, running together on a
  live camera image.
- **[Text generation](#text-generation)**: LSTM and Transformer language models for Polish literature.

## At a glance

| Project | Approach | Result |
|---|---|---|
| [Content-based kNN](machine_learning/task_1) | separate model per user, learned feature weights | 44.1 % accuracy |
| [Decision tree and random forest](machine_learning/task_2) | own CART and bagging, one model per user | 37.9 % / 41.3 % accuracy |
| [Person similarity](machine_learning/task_3) | user-based collaborative filtering | **57.7 % accuracy** |
| [Matrix factorization](machine_learning/task_4) | own gradient descent in NumPy | 41.1 % accuracy, lowest RMSE (1.21) |
| [Face attributes](deep_learning/task_1) | custom CNN and fine-tuned ResNet18 | **99.2 %** eyeglasses, **98.5 %** gender |
| [Face detection](deep_learning/task_1) | Faster R-CNN trained without pretrained weights | **0.835** validation mAP@0.5 |
| [Text generation](deep_learning/task_2) | LSTM and Transformer language models | – |

Recommender results are for a held-out test set with six possible ratings (0–5). Face attribute results are for the
CelebA test split.

## Movie recommender

**Problem.** 358 people rated 90 out of 200 movies each. Predict the exact rating (0–5) they would give to 30 more.

The kNN models, the decision tree, the random forest and the matrix factorization are our own implementations.
scikit-learn is used only around them, for TF-IDF, metrics and cross-validation.

| Approach | Accuracy | Accuracy ±1 | MAE | RMSE |
|---|---|---|---|---|
| Content-based kNN ¹ | 44.1 % | 77.4 % | 0.890 | 1.356 |
| Decision tree | 37.9 % | 69.7 % | 1.090 | 1.572 |
| Random forest | 41.3 % | 71.7 % | 1.029 | 1.532 |
| Person similarity | **57.7 %** | 80.4 % | **0.721** | 1.261 |
| Matrix factorization | 41.1 % | **80.8 %** | 0.837 | **1.212** |

¹ Also uses the rating patterns of other users. With movie metadata only, it reaches 40.6 % in cross-validation.

**What we learned**

- **Taste is hard to read from metadata.** Always predicting a person's most common rating gives 41.1 % in
  cross-validation. Models that see only genres, cast or budget do not clearly beat it.
- **Other people are the best predictor.** 105 of the 358 users have a "near copy" who gave the same rating to every
  movie they share. Letting the closest neighbours dominate the vote raised accuracy from 47.5 % to 55.1 % in
  cross-validation.
- **The metric decides the winner.** Matrix factorization minimises squared error, so it is rarely far off but less
  often exactly right.

<p align="center">
  <img src="docs/images/decision_tree.png" width="560" alt="Decision tree trained on the ratings of one user">
  <br><em>A decision tree trained on the ratings of a single user.</em>
</p>

Full comparison: [report (PDF)](machine_learning/report/report.pdf).

## Face analysis

```mermaid
flowchart LR
    A[Camera frame] --> B[Faster R-CNN<br>face detector]
    B --> C[Face crop<br>calibrated to CelebA]
    C --> D[Custom CNN<br>eyeglasses]
    C --> E[ResNet18<br>gender]
    D --> F[Labels on the image]
    E --> F
```

- **Custom CNN** with 1.17 M parameters. Only 6.5 % of the training faces wear eyeglasses, so the loss is weighted.
- **ResNet18** adapted in two stages: transfer learning with a frozen backbone, then fine tuning of the whole network.
- **Faster R-CNN** with a MobileNetV3 backbone, trained on WIDERFace from random weights.

The classifiers were also tested on 358 hand-labelled faces from WIDERFace, a dataset they had never seen:

| Model | CelebA test | WIDERFace |
|---|---|---|
| Eyeglasses, custom CNN | 99.2 % | 97.8 % |
| Gender, ResNet18 | 98.5 % | 90.5 % |

The gender label is the binary `Male` attribute of CelebA. The larger drop on WIDERFace comes with harder images, such as
small children, profiles and partly hidden faces.

<p align="center">
  <img src="docs/images/detector_curves.png" width="760" alt="Detector loss and mAP during training">
  <br><em>The detector's validation loss is a poor guide to its quality, so early stopping follows mAP instead.</em>
</p>

Details of the architecture, data and training: [project README](deep_learning/task_1/README.md).

## Text generation

**Goal.** Train language models in PyTorch that continue a given prompt in the style of *Pan Tadeusz* by Adam Mickiewicz,
and compare three approaches:

- **LSTM** that predicts the text character by character.
- **Transformer decoder** with positional encoding and a causal attention mask, on the same characters.
- **Different tokenizer and more text**, to see how the vocabulary and a larger training set change the results.

The models are compared by perplexity and by the text they generate. Full task description (in Polish):
[TASK.md](deep_learning/task_2/TASK.md).

## Running the code

The recommenders and the face analysis project each have their own `README`, `requirements.txt` and `Makefile`.

**Recommenders.** The ratings and movie metadata are included:

```bash
cd machine_learning/task_3
python3 -m venv .venv && source .venv/bin/activate
make install
make evaluate      # 5-fold cross-validation
```

**Face analysis.** CelebA and WIDERFace have to be placed in `data/`, and the trained weights are not in the repository:

```bash
cd deep_learning/task_1
make install
make train train-detector
make camera-cnn    # live demo
```

## Repository structure

```
machine_learning/
  task_1/    content-based kNN
  task_2/    decision tree and random forest
  task_3/    person similarity
  task_4/    matrix factorization
  report/    comparison of all approaches
deep_learning/
  task_1/    face detection and attribute recognition
  task_2/    text generation
```

## Authors

[Łukasz Pelikan](https://github.com/Senegalion) and Bartosz Nowacki

Movie metadata comes from [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or
certified by TMDB. Face images come from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and
[WIDERFace](http://shuoyang1213.me/WIDERFACE/).
