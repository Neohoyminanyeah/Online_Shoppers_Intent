side notes


DATA:
- 125 duplicate rows
- test with/without PageValues
- no missing values, so nothing is filled in
- no outliers were removed
- log10(1+x) on pagecounts, durations, and PageValues cause of their long right tails
- split 60/20/20 train/validation/test (each piece has 15.5% of buyers
- 19 rare codes (<1% of sessions) grouped into "other"

data source:
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset


MODELING:
- ROC-AUC is the main metric cause AUC measures how well a model ranks buyers above non-buyers
- both real models beat the one-feature rule (0.92 v 0.84), so the other features add real information
- balancing doesnt change ROC, but it does change who the model flags. it catches more buyers but at the cost of more false alarms
- without 'PageValues' AUC falls from 0.93 to 0.76, meaning a lot of the predictive power comes from that single feature
- gradient boosting and logistic regression are almost the same
