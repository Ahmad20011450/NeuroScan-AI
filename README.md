# NeuroScan AI: EEG-Based Epileptic Seizure Detection

NeuroScan AI is a deep-learning system that detects epileptic seizures from EEG recordings. A 1D-signal **CNN** classifies the recording segment by segment, and an interactive **Streamlit** web app shows the signal, the detected seizure intervals, and a final per-file decision.

> Final-year project, Electrical Engineering (Programming & Telecommunications), Universitas Sebelas Maret (UNS), Indonesia.

## Features

- Upload an EEG recording in **EDF** format and get an automatic seizure / non-seizure result
- Band-pass filtering (0.5-40 Hz) and normalization with **MNE** and **NumPy**
- Segmentation of the recording into 1-second windows
- Segment-level classification with a trained **CNN** (TensorFlow/Keras)
- Interactive **Plotly** EEG viewer with seizure segments highlighted in red
- Summary cards: recording duration, channel count, total segments, seizure segments
- Table of detected seizure time intervals
- Arabic user interface

## How It Works

1. **Load**: the uploaded `.edf` file is read with MNE.
2. **Filter**: band-pass filter between 0.5 and 40 Hz.
3. **Normalize**: z-score normalization of the whole recording.
4. **Segment**: split into non-overlapping 1-second windows, giving an input of shape `(channels, samples, 1)`.
5. **Classify**: the CNN outputs a seizure probability for each window; a window with probability > 0.5 is marked as seizure.
6. **Decide**: the recording is flagged as containing a seizure when more than 4% of its windows are classified as seizure.

## Results

<!--
Add your real evaluation results here, for example:

| Metric      | Value |
|-------------|-------|
| Accuracy    | XX %  |
| Sensitivity | XX %  |
| Specificity | XX %  |
| F1-score    | XX %  |
-->

## Screenshots

<!-- Add a screenshot of the app here:
![NeuroScan AI interface](docs/screenshot.png)
-->

## Tech Stack

Python, MNE, NumPy, TensorFlow/Keras, Streamlit, Plotly

## Project Structure

```
.
├── app.py                    # Streamlit application
├── cnn_seizure_model.keras   # Trained CNN model (loaded first)
├── cnn_seizure_model.h5      # Same model, legacy format (fallback)
├── seizure_model.pkl         # Saved model object (not used by app.py)
├── run.bat                   # Windows launcher
├── try.py                    # Experiment script
├── requirements.txt
└── data/                     # EEG data (not included)
```

## Installation

```bash
git clone https://github.com/Ahmad20011450/NeuroScan-AI.git
cd NeuroScan-AI
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

On Windows you can also double-click `run.bat`. Then upload an `.edf` file from the dataset below.

## Dataset

The model works on recordings from the **CHB-MIT Scalp EEG Database** (PhysioNet): https://physionet.org/content/chbmit/1.0.0/

The EEG data is not included in this repository because of its size. Download it from the link above.

## Disclaimer

This project is for research and educational purposes only. It is not a medical device and must not be used for clinical diagnosis.

## Author

**Ahmad Azaldeen**, Electrical Engineering graduate (Programming & Telecommunications), UNS, Indonesia.
GitHub: [Ahmad20011450](https://github.com/Ahmad20011450)
