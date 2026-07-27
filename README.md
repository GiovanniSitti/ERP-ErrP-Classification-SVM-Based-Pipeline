# ERP-ErrP-Classification-SVM-Based-Pipeline
This project focuses on the classification of error-related potentials from EEG recordings.

The pipeline loads calibration and test EEG data, extracts relevant ERP events, and creates epochs around each event.
Baseline correction is applied to each epoch before extracting time-window-based features.
For each EEG channel and selected time window, the code computes features such as mean amplitude, peak amplitude, and approximate entropy.
These features are used to train a machine learning classifier based on a linear Support Vector Machine.
The classifier includes feature standardization and balanced class weighting to handle differences between error and non-error events.
