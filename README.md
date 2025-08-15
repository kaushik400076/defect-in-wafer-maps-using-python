Wafer Map Defect Pattern Classification 

This project implements a Convolutional Neural Network (CNN) to automatically classify defect patterns on semiconductor wafer maps. The aim is to help semiconductor manufacturers quickly pinpoint the root causes of wafer failures, reducing investigation time and manufacturing costs.

 What are Wafer Maps?

A wafer is a thin, circular slice of semiconductor material (usually silicon) used to fabricate microchips. During production, chips undergo electrical testing to determine which are functional and which have defects. These results are represented visually in a wafer map, where patterns of failing chips reveal potential failure mechanisms in the manufacturing process.

Dataset & Preprocessing

I used the MIR-WM811K Corpus, a public dataset containing over 800,000 real wafer maps. The data was originally stored as pickle files, with many wafers unlabeled.

Preprocessing steps:

Filtering – Kept only the 25,519 labeled wafers flagged as "failed" for analysis.

Feature Engineering – Converted the 2D NumPy wafer maps (with values for fail/pass/empty) into a binary format.

Resizing – Normalized all maps to 48×48 pixels, which yielded the best model performance.

Label Encoding – Encoded string-based defect labels into categorical values.

Class Imbalance Handling – Discovered significant imbalance (e.g., edge-ring = 48.5% vs. near-full = 0.3%). Chose recall as the primary evaluation metric to ensure minority classes were detected.

Model Architecture & Training

I built a CNN optimized for multi-class classification, with the final layer using softmax activation to output probabilities across eight defect classes.

Training process:

Hyperparameter Tuning – Used 5-fold cross-validation to select parameters:

Optimizer: Adam

Learning Rate: 0.0003

Batch Size: 32

SMOTE Oversampling (Tested & Dropped) – Tried generating synthetic minority class samples, but recall dropped from 0.46 → 0.22, so I reverted to the original distribution.

Final Training & Evaluation – Trained on the full dataset with tuned parameters and tested on held-out data.

 Results

Test Recall: 0.56

Test Accuracy: 0.66

Cross-Validation Recall: 0.81 (good generalization despite imbalance)

This project demonstrates how CNNs can automate wafer defect classification—an area where leading semiconductor companies are increasingly applying machine learning for quality control.

