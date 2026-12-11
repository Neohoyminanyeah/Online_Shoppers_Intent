

# Predicting Online Shoppers Intention
This repository applies logistic regression and gradient boosting to browser behavior from an online store to predict whether visit results in a purchase using the "UCI Online Shoppers Purchasing Intention dataset" (https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

## Overview
This is a binary classification problem, where we want to predict whether someone shopping online will make a purchase based on what they did during their online session. There are 12,330 sessions to look over, with only 15.5% of sessions becoming a purchase. Because of the imbalance, i used ROC AUC as the main metric and also reported how many real buyers each model catches. I cleaned the data, compared two simple baselines, then trained logistic regression and gradient boosted trees, with and without weighting. the best model (gradient boosting with balanced class weights) reached a test ROC AUC of 0.927 (vs 0.84 for a one-feature rule) and caught 80% of buyers. Most of the power comes from that one feature, "PageValues", because without it, AUC drops to 0.76.

## Summary of Workdone
#### Data
There was one CSV table with 17 features and 12,330 rows (each row being one session). There were no missing values, and 1908 sessions were purchases, 10,422 were not. The output 'Revenue' (True/False) said whether a session ended in a purchase. I did a 60/20/20 stratified split, so that each part kept 15.5% of buyers.

#### Preprocessing
There were 0 missing values, and 125 exact duplicates. Each duplicate was kept cause all of them are 1 to 2 page visits lasting 0 seconds, which different visitors can produce identically. There were some extreme sessions, but no outliers were removed (they were instead compressed with a log scale since the visits still did happen). log10(1+x) was applied to page counts, durations, and PageValues, which all have long right tails. Month, VisitorType, and the four integer-coded categories were one-hot encoded, after grouping codes seen in <1% of sessions into 'Other' That turned 17 features into 58 columns.

#### Data Visualization
![Log Histograms](figures/numeric_hists_log.png)

Compares buyers (red) to non-buyers (blue) with normalized historgrams, so the shapes can be compared despite the class imbalance. 

![Rate](figures/categorical_purchase_rate.png)

November has the highest purchasing rate, and February has the lowest. New visitors buy more often than returning ones.

#### Problem Formulation
The input was 58 features per session after cleaning and one-hot encoding. Output was the probability that the session ends in a purchase. The baselines were just always guessing "no purchase," and a one-feature rule ('PageValues > 0'). The models used were logistic regression cause its simple and easy to interpret, as well as gradient boosted trees, which are usually the strongest method for tabular data. Each one was trained with and without balanced class weights, which makes mistakes on the rare buyers class count more. Default hyperparameters were used;  the goal was a working, well-understood pipline..

#### Training

Training used scikit-learn on a Macbook CPU and takes a few seconds per model. Models were trained on the training set and compared on the validation set. The chosen model was then retrained on train + validation and evaluated once on the untouched test set. The only main difficulties was that NumPy 2.0 for MacOS kept printing false "divide by zero matmul" warnings during logestic regression.

### Performance Comparison

ROC AUC measures how well a model ranks buyers above non-buyers. Recall is the share of real buyers the model catches, and precision is how often its "buyer" guesses are right.

| Model (validation set) | ROC AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|
| Always "no purchase" | 0.500 | 0.00 | – | 0.845 |
| Rule: PageValues > 0 | 0.839 | 0.80 | 0.55 | 0.868 |
| Logistic regression | 0.916 | 0.53 | 0.70 | 0.892 |
| Logistic regression, balanced | 0.920 | 0.81 | 0.54 | 0.863 |
| Gradient boosting | 0.927 | 0.60 | 0.73 | 0.903 |
| **Gradient boosting, balanced** | **0.929** | **0.78** | **0.56** | **0.873** |
| Gradient boosting, balanced, *no PageValues* | 0.761 | 0.60 | 0.31 | 0.729 |
| **Final model on TEST set** | **0.927** | **0.80** | **0.56** | **0.871** |
^table was assisted with AI

![ROC curves](figures/roc_validation.png)

#### Conclusions

Both models clearly beat the one-feature rule, so other features add real information. Gradient boosting and logistic regression perform almost identically, which suggests that the problems are "simple" once the features are cleaned and log-scaled. class weighting doesnt change AUC, but it changes who gets flagged. 'PageValues' carries most of the predictive power. It is the average value of the pages a visitor saw before reaching a transaction page, so it partly reflects purchase behavior itself. The model is still useful, but this should be kept in mind when interpreting it. 

#### Future Work
- Tune the decision threshold for a specific buisness goal.
- Tune hyperparameters with cross-validation instead of a single validation split.
- Look at which features the model relies on and try a model built only from information available early in a session.


#### Reproducing Results
Clone this repository and install packages. Open Jupyter ('jupyter lab') and run the notebooks top to bottom. The data downloads automatically from the 'ucimlrepo' package, meaning no manual downloaded is needed.

#### Overview of Files in Repository
- '01_Visualization.ipynb': loads the data, builds the feature table, and compares every feature between buyers and non-buyers.
- '02_DATA_CLEANING.ipynb': cleaning, encoding, scaling, the train/val/test split, baselines, models and the final test-set result
- 'figures/': plots saved by the notebooks.
- 'NOTES.md': running lof of what was done and noticed, as well as some decisions
- 'requierments.txt': Python packages needed

#### Software Setup
numpy, pandas, matplotlib, scikit-learn, ucimlrepo and jupyter (exact versions in `requirements.txt`). All install with pip.

## Citations
- Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q.
