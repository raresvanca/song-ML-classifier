# Song genre classifier

A simple song genre classifier using PyTorch.
I used the GTZAN dataset, which can be downloaded from Kaggle. See the [Data](DATA.md) section for more details.
I also added some other songs into the training set, which are not part of the GTZAN dataset.

# Accuracy
The latest model has an accuracy of **~95%** on the test set.

# Usage
To test the model, run the following command:
```bash
python training/src/test.py <song_path> --device <cpu|cuda>
```

# Installation
1. Clone the repository:
2. Install pytorch and torchaudio for your system.
3. Install the requirements into a virtual environment:
```bash
pip install -r requirements.txt
```

# Roadmap
- [x] Add a simple song genre classifier using PyTorch.
- [x] Add a simple training script to train the model.
- [x] Train the model.
- [x] Add a simple test script to test the model.
- [ ] Create a deployment binary for the model using C++ and LibTorch.
- [ ] Create a version of the model that can run on embedded devices (e.g. Raspberry Pi), which classifies the song genre in real-time using a microphone.