# CNN from Scratch on MNIST

Neural Networks course project, idea 2: "CNN from scratch".

**Team:** Mahmoud Abbas (241017381), Moataz Ayman (241015922)

The whole project is **one Python file: `cnn_from_scratch.py`**. It holds a convolutional neural network written by hand in NumPy (convolution, max pooling, ReLU, dense layers, softmax cross-entropy, backpropagation and the Adam optimiser), the gradient checking, the sanity checks, training, analysis and the desktop GUI. No deep-learning framework is used.

## How to run

```bash
pip install -r requirements.txt               # numpy, pillow, matplotlib

python cnn_from_scratch.py                    # the GUI (live demo)
python cnn_from_scratch.py gradcheck          # gradient checking, ~5 s
python cnn_from_scratch.py sanity             # loss-at-start and overfit checks, ~30 s
python cnn_from_scratch.py train              # train 10 epochs on 55,000 images, ~6 min
python cnn_from_scratch.py analyze            # results and charts in results/
```

`train` also takes `--epochs`, `--batch`, `--lr` and `--seed`. The trained model is already in `models/`, so the GUI works straight away. tkinter comes with Python on Windows and macOS; on Linux, `sudo apt install python3-tk`. Only the GUI needs tkinter.

## The GUI

| Tab | What it does |
|---|---|
| Draw | Draw a digit; the prediction updates as you draw. Shows the 28×28 image the network receives and the first layer's 16 feature maps. Left mouse draws, right mouse erases, C clears. |
| Test images | Browse the 10,000 test images, jump to mistakes, evaluate the whole set. Click a confusion-matrix cell to step through those mistakes. |
| Train | Train a new network from scratch with live charts. The other tabs use it straight away; "Save as default model" keeps it. |
| Checks | Gradient checking (tick the box to plant a bug and watch it fail) and the two sanity checks. |
| Network | Architecture, learned filters, training history. |

## Results

| | |
|---|---:|
| Test accuracy (10,000 images never seen in training) | **98.81%** |
| Test mistakes | 119 |
| Trainable parameters | 206,922 |
| Training time per epoch (2-core CPU) | 32.3 s |
| Lines of code for the network (sections 2 and 3) | 164 |

- **Gradient checking:** worst relative error 2.5e-10 over every layer and every weight (below 10⁻⁷ means correct). A bug planted in `col2im` makes the checks fail.
- **Loss at the start:** 2.48, close to the expected ln(10) = 2.30.
- **Overfit 100 images:** 100% training accuracy at step 23.
- Most common mistake: 7 read as 2 (17 times), mostly 7s written with a crossbar.

## Architecture

```
Input 1x28x28
Conv 3x3, 16 filters, padding 1 -> ReLU -> MaxPool 2x2   -> 16x14x14
Conv 3x3, 32 filters, padding 1 -> ReLU -> MaxPool 2x2   -> 32x7x7
Flatten -> Dense 128 -> ReLU -> Dense 10 -> Softmax
```

## Folder

| | |
|---|---|
| `cnn_from_scratch.py` | All the code |
| `data/` | MNIST (downloaded automatically if missing) |
| `models/` | Trained weights (`numpy_cnn.npz`) and starting weights |
| `results/` | Training history, test results, charts used in the slides |
| `presentation/` | The PowerPoint, with speaker notes |
