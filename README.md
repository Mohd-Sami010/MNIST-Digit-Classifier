# MNIST Digit Classifier: Dense Network vs CNN, with a Live Drawing Demo

A handwritten digit classifier built with TensorFlow/Keras. It compares a simple dense neural network against a convolutional neural network (CNN), analyses where the best model fails, and serves it in a Streamlit app where you draw a digit and get a live prediction.

[![I trained a neural network to read handwriting.](https://img.youtube.com/vi/60Pmsg2ihT4/maxresdefault.jpg)](http://www.youtube.com/watch?v=60Pmsg2ihT4)

## Results

| Model | Test accuracy | Parameters | Training time* | Test errors (of 10,000) |
|---|---|---|---|---|
| Dense baseline | 97.69% | 101,770 | 2 min 16 s | about 231 |
| **CNN** | **99.26%** | 225,034 | 6 min 15 s | **74** |

\*Measured on my own machine; times will vary with hardware.

The CNN makes roughly two-thirds fewer mistakes than the dense baseline, at about 2.2x the parameters and 2.7x the training time.

## Key findings

- **The dense model overfits.** By epoch 10 its training accuracy (99.66%) is well above its validation accuracy (97.95%), and its validation loss stopped improving. The CNN with dropout keeps the two much closer (99.52% training vs 99.35% validation).
- **Most common confusion: 4 and 9.** The CNN confuses 4 with 9 in 11 test images (7 + 4), followed by 2 predicted as 7 and 5 predicted as 3 (5 each). Many of these digits are ambiguous even to a human.
- **No weak class.** Precision, recall and F1 are 0.99 or higher for every digit.

![Confusion matrix](images/confusion_matrix.png)

## Experiments

<!-- TODO: fill in after running the experiments, or delete this section. Change one thing at a time. -->

| Experiment | Setting | Validation accuracy | Observation |
|---|---|---|---|
| Dropout | 0 / 0.3 / 0.5 | | |
| Learning rate | 0.01 / 0.001 / 0.0001 | | |

## How it works

**Model.** Images are normalised to the 0 to 1 range and labels are one-hot encoded. The CNN is:

```
Input (28x28x1)
→ Conv2D (32 filters, 3x3) → MaxPooling (2x2)
→ Conv2D (64 filters, 3x3) → MaxPooling (2x2)
→ Flatten → Dropout (0.3) → Dense (128, ReLU)
→ Dense (10, softmax)
```

It is trained with the Adam optimizer and categorical cross-entropy loss for 10 epochs, using 10% of the training data as a validation set. The test set is only used at the end.

**App.** The Streamlit app loads the saved model once and classifies either a drawing from the canvas or an uploaded image. Raw drawings do not look like MNIST digits, which are white on black, scaled to fit a 20x20 box and centred by their centre of mass inside a 28x28 frame. `preprocess.py` applies the same steps (invert if needed, crop to the ink, scale, centre) before prediction. Without this, accuracy on hand-drawn digits drops sharply.

## Limitations

- The model is trained only on MNIST, whose digits are clean, centred and fairly uniform in style. Real handwriting differs in thickness, slant and shape, so accuracy on hand-drawn digits is lower than the test score.
- Hand-drawn test: **17 of 20** digits correct (2 per digit). Mistakes were mostly on 4, 2 and 9.
- The confidence shown in the app is the softmax output, which is not a calibrated probability. The model can be very confident on input it has never seen, such as letters or doodles.
- The app expects a single digit. It does not segment multi-digit numbers.

## Run it locally

```bash
git clone https://github.com/Mohd-Sami010/MNIST-Digit-Classifier.git
cd MNIST-Digit-Classifier
pip install -r requirements.txt
streamlit run app.py
```

`cnn_model.keras` must be in the same folder as `app.py`. To retrain, run `MNIST-Digit-Classifier.ipynb` and it will save a fresh model.

If the drawing canvas does not load (the `streamlit-drawable-canvas` package can be incompatible with some Streamlit versions), the app still works through its **Upload image** tab.

## Project structure

```
├── MNIST-Digit-Classifier.ipynb   # data, baseline, CNN, comparison, error analysis
├── app.py                         # Streamlit app
├── preprocess.py                  # converts drawings to MNIST-style 28x28 input
├── cnn_model.keras                # trained model
├── requirements.txt
└── images/                        # demo GIF and plots used in this README
```

## Tech stack

Python, TensorFlow/Keras, scikit-learn (metrics), NumPy, Matplotlib, Seaborn, Pillow, Streamlit