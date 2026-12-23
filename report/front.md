@center **Yuan Ze University**

@center **College of Computer Science and Engineering**

@center CS531 Data Science

@title Revisiting Adaptive Multiscale Attention for Tabular Data

@center Reproducibility, Fair Benchmarking, and Faithfulness of Attention-based Explanations

@center *Reproduction study of:* V. Dentamaro et al., “An interpretable adaptive multiscale attention deep neural network for tabular data,” *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 36, no. 4, 2025.

@center **Final Project Report**

@center Student: Dinh Ha Khang

@center Student ID: 1156057

@center December 2026

@pagebreak

# Abstract {-}

Adaptive Multiscale Attention (AMA) is a neural network for tabular data published in IEEE TNNLS in 2025. The paper claims that AMA reaches the best F1 on several small datasets and that its attention explains the model. This project reimplements AMA from the paper's description and tests both claims on five real datasets and four synthetic datasets whose important features are known.

**Reproduction.** With 10-fold cross-validation repeated 10 times, the paper's value lies inside the 95% confidence interval for 22 of 24 baseline configurations, but for only 11 of 16 AMA configurations. In the other five, the paper reports a higher score than the reproduction.

**Fair comparison.** When every model is tuned with the same budget in nested cross-validation, AMA is not the best model on any dataset. Logistic Regression, SVM and MLP lead on the three small datasets, and CatBoost leads on Arrhythmia and California Housing. Five datasets are too few for an overall ranking (Friedman p = 0.21).

**Faithfulness.** Attention always beats random feature selection against the known answer. On a nonlinear regression task, however, it finds only 62% of the important features, while permutation importance on the same model finds all of them. On Breast Cancer, changing only the random seed leaves 25% overlap in the top three features. The three features the paper selects with AMA give F1 = 0.884 in the rerun, not 0.976.

**Removing components.** The excitation branches help clearly only on the largest dataset, and the trainable attention layer has no measurable benefit. The report also shows that the add and avg merges are the same function.

*Keywords:* tabular data, attention, reproducibility, nested cross-validation, model explanation, faithfulness.

# Contents {-}

@toc

@pagebreak
