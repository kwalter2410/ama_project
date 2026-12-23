# Introduction

Tabular data are common in medicine, finance and management [2]. Deep learning dominates images, audio and text, but gradient-boosted trees such as XGBoost [3], LightGBM [4] and CatBoost [5] remain the default choice for tables. Large comparisons show that new neural networks often win only on the datasets chosen by their own authors, and that the gap shrinks or reverses once the baselines are tuned carefully [6, 7, 8, 9].

Dentamaro et al. [1] propose Adaptive Multiscale Attention (AMA), a network that combines parallel excitation branches with a trainable attention layer. They make two main claims. First, AMA has the best or close to the best F1 on seven classification tasks, including very small ones. Second, its learned attention explains the model directly, without a post-hoc method.

Both claims matter if they hold, especially in medicine, where data are scarce and explanations affect decisions. The paper's evaluation leaves several questions open, however. The baselines use default parameters, there is no statistical test, normalisation is described as a step before training, and the explanations are only illustrated with plots on one dataset. This project therefore asks four questions:

- **RQ1 (Reproduction).** Does an independent implementation reach the F1 reported in the paper?
- **RQ2 (Fair benchmark).** Where does AMA stand when AMA and the baselines are all tuned with nested cross-validation?
- **RQ3 (Faithfulness).** Does AMA's attention point to the features that really matter?
- **RQ4 (Removing components).** How much does each component of the architecture contribute? Each component is removed in turn, and the change in score is measured (an ablation study).

The contributions are:

- an independent PyTorch implementation of AMA with unit tests for its equations, and a leakage-free evaluation pipeline;
- a nested cross-validation benchmark with statistical tests;
- a quantitative test of attention on data with known answers, including a rerun of the paper's feature-selection experiment;
- two properties of the architecture that the paper does not mention: the add and avg merges are the same function, and the Hadamard merge loses signal as the number of branches grows.

# Background

**Machine learning on tables.** Columns have different scales and types, there is no spatial structure between them, and samples are often few. Grinsztajn et al. [6] show that trees cope well with uninformative features and irregular target functions. Gorishniy et al. [8] find that many complex architectures do not beat a simple ResNet when all are tuned equally. McElfresh et al. [9] compare 19 algorithms on 176 datasets and conclude that, on many datasets, light tuning of a tree model matters more than choosing between trees and networks. Conclusions about a new architecture therefore depend strongly on how the baselines are tuned.

**Attention and squeeze-and-excitation.** Squeeze-and-Excitation [10] learns a weight in (0, 1) for each channel of a feature map, using two dense layers of which the first compresses the input. AMA applies this idea to tables: each column acts as a channel, and several blocks with different compression ratios run in parallel. TabNet [11] also uses attention on tables, but in a sequence of decision steps.

**Faithful explanations.** An explanation is *faithful* if it reflects how the model really makes its prediction. Jain and Wallace [12] show that attention weights in language models often disagree with gradient-based measures. Wiegreffe and Pinter [13] reply that the conclusion depends on the definition of explanation. The practical lesson is to test attention rather than assume that it explains the model. Here it is compared with three references:

- **SHAP** [14] divides a prediction among the features using Shapley values. TreeSHAP [15] computes it exactly for trees.
- **Permutation importance** [16] is the drop in performance when one column is shuffled.
- **The deletion curve** [17] removes features in order of importance. The faster performance falls, the more faithful the ranking.

**Leakage and selection bias.** Kapoor and Narayanan [18] document data leakage in at least 294 papers from 17 fields. Two forms matter here: preprocessing on the full dataset before splitting, and selecting features on the full dataset before cross-validation, which can cause a very large bias [19]. Choosing hyperparameters on the same folds used to report results is also optimistic [20]. Nested cross-validation avoids this.

# The AMA model

## Architecture

{#fig-arch} shows the computation. Let *f* be the number of features. AMA runs *n* excitation branches in parallel, where *n* grows slowly with *f*:

$$ n=max(2,⌈√f⌉) $$

The rounding brackets are missing in the published PDF; I read them as rounding up. Branch *i* has a compression ratio *r_i*, evenly spaced in [1/n, 1], and computes one weight per feature:

$$ s_i=σ(W_2^((i)) " ELU"(W_1^((i)) x)), W_1^((i))∈R^(f r_i×f), W_2^((i))∈R^(f×f r_i ) $$

![The AMA architecture. The excitation branches (blue) produce a weight for each feature; the TrA layer (orange) mixes the weighted features. [#fig-arch]](diagram_ama.png)

The vectors are merged into *W_l* in one of four ways:

$$ W_l=∑_(i=1)^n▒s_i " (add)",  1/n ∑_(i=1)^n▒s_i " (avg)",  ∏_(i=1)^n▒s_i " (Hadamard)",  P[s_1;…;s_n ]" (concat)" $$

The result is normalised with LayerNorm [21], multiplied element-wise with the input, and normalised again. The trainable attention layer (TrA) then applies an f × f weight matrix *W_t*:

$$ W_lz=LN(W_l )⊙x,  z=LN(W_lz ),  TrA=z σ(W_t ),  W_t^((0))=τI, τ=0.1 $$

Two dense ELU layers with *f* neurons follow, then a softmax output for classification or a linear output for regression. The paper defines the global importance of feature *j* over *k* samples as

$$ ϱ_j=1/k ∑_(i=1)^k▒|W_lz (x_i )_j | $$

This is *not only* an attention weight. It is the normalised weight multiplied by the input value, so ϱ differs between features even when attention is nearly constant.

## Ambiguities in the paper

The paper does not give source code in its main text, so some details had to be inferred. {#tab-amb} lists the choices made here. Three of them are tested against an alternative in RQ4.

@table ambiguities | Ambiguous points in the paper and how this project resolves them. [#tab-amb]

## Theoretical observations

**Add and avg are the same function.** For any *c* > 0, LayerNorm satisfies LN(c·v) = LN(v) if its numerical constant ε is ignored. The avg merge is the add merge divided by *n*, and LayerNorm follows immediately. Both variants therefore have the same output and the same gradients for any parameters, and must follow the same training path from the same initialisation. Any difference in their scores can come only from ε, rounding error, or randomness between runs.

**The Hadamard merge loses signal.** Each s_i lies in (0, 1), so the product of *n* branches shrinks exponentially, to about 2^{−n} when values are near 0.5. LayerNorm restores the scale but not the balance: most features end up near the same small value and a few dominate.

**Initialisation of W_t.** At initialisation, *z* sums to 0 over the features. If W_t = 0 (Section V of the paper), every entry of σ(W_t) is 0.5, so TrA = 0.5·Σz = 0 for every input, and no gradient reaches the excitation branches. If W_t = 0.1·I (Section III-B), TrA ≈ 0.025·z. Both choices nearly block the signal at the first step.

All three properties are checked by unit tests in `tests/test_ama.py`.

# Data

## Real datasets

Five datasets are used ({#tab-data}). They cover different shapes: from 303 to 20,640 samples, from 8 to 261 features, balanced and strongly imbalanced classes, and one regression task. The first four appear in Table II of the paper. California Housing adds regression and a much larger sample.

@table datasets | The real datasets. Baseline F1 is the weighted F1 of always predicting the largest class. [#tab-data]

Cleaning at load time never depends on the train/test split:

- **Breast Cancer Wisconsin (Diagnostic):** the patient ID is dropped. The paper lists 32 columns and mentions the rank of the "identifier", which suggests it kept the ID as a feature.
- **Heart Disease (Cleveland):** five classes, as in the paper. Nominal columns are one-hot encoded inside each fold.
- **Diabetic Retinopathy Debrecen:** all 19 features are used.
- **Arrhythmia:** column `J` (83% missing) and 17 constant columns are dropped, which leaves 261 features for 452 samples.
- **California Housing:** the target is capped at 5.0 for 4.7% of the samples.

## Exploratory analysis

Three properties of the data shape the evaluation.

**Class imbalance.** The largest class is 12.6 times the smallest in Heart and 122.5 times in Arrhythmia, where one class has only 2 samples ({#fig-class}). Weighted F1 is therefore used, as in the paper, together with stratified folds and repeated cross-validation.

![Class distribution of the four classification datasets. [#fig-class]](eda_class_distribution.png)

**Different scales.** Feature standard deviations within Breast Cancer differ by a factor of about 2·10⁵. Scaling is essential for AMA, SVM, MLP and linear models, and must be fitted inside the fold.

**Redundant features.** Breast Cancer has 26 feature pairs with |Spearman ρ| > 0.9, mostly radius, perimeter and area. When features can replace each other, an importance ranking has no unique correct answer. This is why RQ3 also needs synthetic data.

## Synthetic data with known answers

Testing an explanation requires knowing which features determine *y*. Four sets are generated with 2000 samples and 20 features each, of which 5 matter ({#tab-synth}). Columns are shuffled so that position reveals nothing.

@table synthetic | The four synthetic datasets. [#tab-synth]

In the Friedman sets [22], y = 10·sin(π·x₁·x₂) + 20·(x₃ − 0.5)² + 10·x₄ + 5·x₅ + noise, with both an interaction and a non-monotonic effect. `synth_corr` imitates Breast Cancer: each true feature has two noisy copies (correlation about 0.95) that do not produce *y*.

# Methods

## Leakage control and protocols

Every preprocessing step that learns parameters (median or mode imputation, z-score scaling, one-hot encoding) sits in a scikit-learn `Pipeline` and is refitted on the training part of each fold. A unit test checks this. {#tab-proto} summarises the protocol for each question.

@table protocols | Evaluation protocol for each research question. [#tab-proto]

**RQ1** uses the paper's fixed configuration: Adam, learning rate 0.01 decayed by 0.9 every 50 steps, batch size 128, 150 epochs. Baselines also follow the paper (RF with 100 trees, XGBoost with depth 6 and learning rate 0.3, default CatBoost, one-hidden-layer MLP with 0.8f neurons, RBF SVM with γ = 1/f). Logistic Regression and LightGBM are added, and a deliberately leaky protocol is run to measure the effect of leakage.

**RQ2** uses nested cross-validation ({#fig-nested}). Five outer folds evaluate; three inner folds choose hyperparameters with 20 Optuna [23] trials per model. AMA receives the same budget. Tuning only the baselines would bias the comparison in the opposite direction from the paper. The search spaces are in Appendix A.

![Nested cross-validation in RQ2. The outer test fold is never used to choose hyperparameters. [#fig-nested]](diagram_nested_cv.png|w=14)

**RQ3** splits the data 60/20/20 for training, computing importance, and scoring the deletion curve, so no method sees the labels it is scored on. Each experiment is repeated with 10 seeds. **RQ4** compares each variant with AMA-add on the same 15 folds.

## Statistical tests

Cross-validation folds share training data, so fold scores are not independent and an ordinary t-test gives p-values that are too small. The correction of Nadeau and Bengio [24] is therefore used for the variance of the mean of *J* differences:

$$ Var=(1/J+n_test/n_train ) s^2 $$

Many models over many datasets are compared with the Friedman test on ranks with the Nemenyi post-hoc test [25]. Two models differ if their average ranks differ by more than the critical difference (CD). Multiple p-values are corrected with Holm's method. With 5 datasets and 9 models the Friedman–Nemenyi procedure has very low power, so failing to reject does not show that the models are equivalent.

## Implementation

The code is written in Python 3.10 with PyTorch, scikit-learn, XGBoost, LightGBM, CatBoost and Optuna ({#tab-code}). Each finished fold is written to a CSV file immediately, so interrupted experiments can resume. A unit test confirms that parallel and sequential runs give identical results.

@table code_modules | Main modules of the source code. [#tab-code]

# RQ1: Reproduction

## Overall result

{#fig-rq1} and {#tab-rq1} compare the reproduced weighted F1 with Table II of the paper. Each value is the mean of 100 folds (10-fold cross-validation repeated 10 times).

![Weighted F1 of the reproduction (blue) and of the paper (orange). LogReg and LightGBM are not in the paper. [#fig-rq1]](rq1_reproduction.png|w=13)

The baselines reproduce well. The paper's value lies inside the 95% confidence interval for 22 of 24 baseline configurations, so the data, the splits and the metric are compatible.

AMA reproduces less well, and the deviation has a clear direction. The paper's value is inside the interval for 11 of 16 configurations, and in all five others the paper is *higher* ({#tab-gap}). On average the reproduced scores are 0.024 below the paper for AMA but 0.008 above it for the baselines.

@table rq1_table | Weighted F1 of the reproduction and of the paper. Bold: best reproduced value for each dataset. [#tab-rq1]

@table rq1_gap | The five AMA configurations whose published value lies outside the confidence interval. [#tab-gap]

Two of these are the paper's best model on their dataset: AMA-add on Arrhythmia and AMA-hadamard on Heart. AMA-concat, in contrast, reproduces on all four datasets. I cannot identify the cause. Three explanations fit the evidence: an implementation detail that was inferred differently, an optimistic bias from reporting the best of four high-variance variants, or small differences in the data, such as the removal of constant columns.

## AMA against untuned baselines

The text of the paper says that an AMA variant is best on all four datasets. In the reproduction this holds only on Diabetic Retinopathy, where AMA-concat beats Logistic Regression by 0.005 (p = 0.74). Logistic Regression, which the paper does not include, is best on Breast Cancer and Heart. On Arrhythmia, CatBoost beats every AMA variant by 0.091 to 0.157, and these differences remain significant after Holm correction (p < 0.001).

## Data leakage does not explain the gap

I expected leakage to matter, but it does not. Preprocessing on the full dataset and keeping the ID column changes F1 by at most 0.003, in both directions, and never significantly (four models on four datasets). Z-scoring uses only feature means and standard deviations, not labels, and these hardly change when 10% more data are added. Normalising before splitting is still a methodological error, but it does not explain the paper's high scores.

## Add and avg in practice

Section 3.3 shows that add and avg are the same function. On three datasets the experiments agree: over 100 folds they differ in 1 fold on Breast Cancer, 2 on Diabetic Retinopathy and none on Heart. On Arrhythmia they differ in 99 of 100 folds, by up to 0.106, although the means differ by only 0.001.

The cause is numerical. Both variants were trained for 300 steps on Arrhythmia from the same initialisation. The largest gap between the two loss curves is 3.2 in 32-bit arithmetic, but below 10^{−6} in 64-bit arithmetic with ε = 0. Unstable training amplifies tiny rounding errors. The paper's gap of 0.060 between add (0.679) and avg (0.619) on Arrhythmia therefore cannot come from the merge itself.

## Irregularities in the published tables

- In Table II, the Heart Disease and Click-Through Rate rows contain four identical entries (SVM, XGBoost, TabNet, CatBoost), although the tasks are unrelated. This is probably a copying error.
- The text says AMA-add beats all other algorithms on Breast Cancer, but Table II gives MLP a higher score (0.97071 against 0.97023).

# RQ2: Fair benchmark

Each model now receives the same tuning budget. AMA-add with the paper's configuration is kept as a reference.

@table rq2_scores | Nested cross-validation results: mean ± standard deviation over 5 outer folds, ordered by average rank. Weighted F1, except MAE for California (lower is better). [#tab-rq2]

AMA is not the best model on any dataset ({#tab-rq2}). The winner depends on the data:

- **Three small datasets with few features** (Breast Cancer, Heart, Diabetic Retinopathy): simple smooth models do best. The top score always belongs to Logistic Regression, SVM or MLP.
- **Arrhythmia and California Housing:** CatBoost is best on both, with F1 0.716 and MAE 0.286.

Tuned AMA has an average rank of 6.0 out of 9, below a plain MLP (4.0). With the paper's configuration, AMA-add has the worst rank (7.8). AMA's best result is third place on Diabetic Retinopathy, 0.007 behind Logistic Regression.

## Statistical comparison

The Friedman test does not reject equal ranks (χ² = 10.9, p = 0.21). The critical difference is 5.37, larger than the gap of 4.2 between the best and worst rank, so all models fall into one group ({#fig-cd}). This means that *there is not enough evidence for an overall ranking*, not that the models are equally good. The same limitation applies to the paper, which compares eleven models on seven classification datasets without a test.

![Critical difference diagram over 5 datasets. The thick bar joins models that do not differ significantly. [#fig-cd]](rq2_cd_diagram.png|w=12.5)

@table rq2_tests | Tuned AMA minus each tuned baseline; positive means AMA is better. In brackets: Nadeau–Bengio p-value, Holm-corrected within each dataset. California shows −ΔMAE. [#tab-rq2test]

On the four classification datasets no difference is significant after correction ({#tab-rq2test}). California Housing, with 20,640 samples, gives a clearer answer: AMA beats the linear model, does not differ significantly from SVM (p = 0.057), and is worse than the other five models. Its error is about 32% higher than CatBoost's.

On Diabetic Retinopathy, AMA scores 0.042 to 0.064 above the four tree models. This advantage is not specific to attention, because Logistic Regression, SVM and MLP beat the trees by similar margins. A likely explanation is that the relationship in these data is smooth.

## Effect and cost of tuning

@table rq2_gain | Change in score from tuning compared with the default configuration (positive is better), with the number of improved folds. California shows −ΔMAE. [#tab-gain]

Tuning helps unevenly ({#tab-gain}). SVM on Arrhythmia gains most (+0.127, to 0.647), so its low score in the paper (0.486) is largely due to default parameters. AMA also gains, on all 5 folds for Heart (+0.036) and Diabetic Retinopathy (+0.049). Optuna chose the concat merge in 19 of 25 searches and add in 6, which agrees with RQ1, where concat was the only variant to reproduce everywhere.

One final AMA fit on California takes about 23 seconds, 3 to 18 times longer than the boosted trees, with a higher error. Timings are indicative only, because folds ran in parallel.

Two limits apply. CatBoost on Arrhythmia reached the 40-minute limit per outer fold and completed 5 to 9 trials instead of 20, yet still ranked first. On California, AMA's selected learning rate was always close to the upper bound of the search space, so a wider range might improve it.

# RQ3: Faithfulness of attention

## Comparison with the known answer

@table rq3_truth | Precision@5 / Spearman correlation with the true importance, mean of 10 seeds. Random selection gives precision@5 = 0.25. C: classification, R: regression. [#tab-truth]

Attention carries real information: it beats random selection on all four sets ({#tab-truth}). On the Friedman classification set it finds all five features in every run. On the linear set, AMA-add's attention reaches 0.84, comparable to permutation importance on the same model (0.90, p = 0.50).

It clearly fails on Friedman regression. Attention reaches only 0.62, while permutation importance and gradient×input on *the same AMA model* both reach 1.00 (p = 0.002). The model has learned the right features; the error lies in reading importance from attention. A plausible reason is that W_lz sits in the middle of the network, and later layers can amplify a feature with a small value or ignore one with a large value.

With correlated copies, all AMA-based methods struggle. For AMA-add's attention, 36% of the top five features are copies and 12% are pure noise, although neither produces *y*. The Hadamard merge gives the least accurate attention on all four sets.

## Deletion curves

The deletion curve replaces features by their mean, most important first, and records how fast AMA's performance falls ({#fig-del}, {#tab-del}). For regression, R² is clipped at 0. With unclipped R², attention looked best on both regression tasks. This was an artefact: with few features left, predictions drift far from the data, R² becomes very negative, and a *poor* ranking receives a small area. I made this change after seeing the first results, and the unclipped results are kept in `results/`.

![Deletion curves of AMA-add. A faster drop means a ranking more faithful to the model. R² is shown before clipping. [#fig-del]](rq3_deletion.png|w=15)

@table rq3_deletion | Area under the deletion curve of AMA-add (lower is more faithful), mean of 10 seeds. Bold: lowest value. p: uncorrected paired Wilcoxon test of attention against the named method. [#tab-del]

By this measure attention does better. It beats a random order on 8 of 9 datasets, and has a smaller area than permutation importance on all four medical datasets (p = 0.019 on Breast Cancer and Diabetic Retinopathy, unclear on the other two). On both regression tasks permutation importance is better (p = 0.010 and 0.023). For real data the 10 seeds share one dataset, so these p-values are only descriptive.

The two tests answer different questions. The deletion curve asks whether attention reflects the *model*; the known answer asks whether it reflects the *process that generated the data*. Attention can do the first without doing the second.

## Stability across seeds

If an explanation reflects the data, it should not change much when only the network's seed changes. With the data and split fixed, AMA-add was trained 10 times. On Breast Cancer, two runs share on average only 25% of their top three features, the Spearman correlation is 0.28, and six different features rank first at least once. Attention is not alone: permutation importance (27%) and gradient×input (15%) are also unstable, probably because the features of this dataset can replace each other. On Diabetic Retinopathy, where `ma1` carries most of the signal, attention is much more stable (top-3 overlap 70%, Spearman 0.81).

One training run is therefore not enough to name the most important feature. The paper concludes from its attention that `symmetry_mean` is the most important feature for detecting breast cancer. In these 10 runs it never entered the top 10 (ranks 11 to 29 of 30).

## Rerunning the paper's feature-selection experiment

To show the value of attention, the paper trains a linear SVM on the top three features of each model (its Table VII). AMA's three features give F1 = 0.976, the highest score reported for Breast Cancer. I reran this experiment with exactly the feature lists printed in the paper.

@table rq3_table7 | Weighted F1 of a linear SVM on three features. The third column uses the feature lists printed in the paper; the last column reselects features inside each training fold. [#tab-t7]

The lists of Random Forest, CatBoost and XGBoost match the paper to within 0.005, so the experiment is set up correctly ({#tab-t7}). Only AMA's list (`symmetry_mean`, `area_se`, `texture_worst`) does not: it gives 0.884, the same level as three random features (0.881).

Because this is a strong statement, I checked further. Trying every suffix (mean, se, worst) for these three measurements gives at most 0.959. Changing the kernel, *C* and scaling gives at most 0.896 for AMA's list. Finally, all 4060 possible feature triples were scored. The best reaches 0.972, and *none* reaches 0.9755. No three features give the published value in this setting, and the reason is unknown.

Attention is still usable for feature selection. When features are reselected inside each fold, AMA's three features reach 0.950, close to Random Forest (0.943), CatBoost (0.955) and XGBoost (0.934). But it is not better than these methods, and three features do not replace all 30 (0.971).

# RQ4: Removing components

@table rq4_table | Difference from AMA-add over the same 15 folds. California shows −ΔMAE, so positive always means better. * marks p (Holm, 45 tests) < 0.05. [#tab-rq4]

**Excitation helps clearly only on the large dataset** ({#tab-rq4}). Without the excitation branches, MAE on California rises by 0.098, from 0.398 to 0.496. Only this change and the removal of both components are significant. On the four small datasets the effect goes both ways and is not significant. The paper instead reports large drops on Diabetic Retinopathy (to 0.681) and Arrhythmia (to 0.441), where the reproduction gives 0.747 and 0.614. The California result needs care: without excitation the network receives LN(x), and with only 8 features this per-sample normalisation removes part of the information.

**TrA does not improve results.** Removing it changes F1 by −0.019 to +0.008 and MAE by 0.002, never significantly. The paper reports that TrA raises AMA-add by 0.087 on Arrhythmia, from 0.592 to 0.679. The reproduction gives 0.595 without TrA and 0.587 with it. Using an element-wise product instead of a matrix product changes scores by at most 0.011.

**The initialisation of W_t affects only the first steps.** As predicted in Section 3.3, both initialisations nearly block the signal at step 0, but the network recovers within about 10 steps on Breast Cancer and after one step on Arrhythmia. Final scores differ by at most 0.014, not significantly. The contradiction between Sections III-B and V of the paper is therefore harmless.

**No merge differs significantly from add.** Concat is higher on three of the four classification datasets, by up to 0.046 on Arrhythmia, and Hadamard is lower on all five datasets. The predicted loss of signal is real: with 17 branches on Arrhythmia, the median of W_l after training is about 5·10^{−14}, and attention concentrates on about 5 of 261 features per sample, against about 213 for add.

# Discussion

@table answers | Answers to the four research questions. [#tab-ans]

Together, these results give no evidence that AMA beats baselines that are well chosen and tuned ({#tab-ans}). The paper's favourable picture rests on a few configurations that could not be reproduced, on missing simple baselines such as Logistic Regression, and on comparisons without tests. This does not make AMA a poor model. On three of the four classification datasets it is within about 0.02 of the best model. Anyone who wants to use it should start with the concat merge.

**Suspicions that turned out to be wrong.** I began with several critical hypotheses, and some failed. Leakage changed F1 by at most 0.003. The contradictory initialisation did not affect the final scores. The paper's baselines were reproducible. And attention was not useless: it reflected the model better than permutation importance on two medical datasets.

**Recommendations for using attention as an explanation.**

1. Compare it with another method on the *same model*, such as permutation importance.
2. Retrain with several seeds and report how stable the ranking is.
3. Interpret groups of correlated features, not single features.
4. Do not read attention as causal.

**Limitations.**

- Five datasets are not enough for conclusions about tabular data in general.
- Without the original code, I cannot exclude that my implementation differs in an important detail.
- TabNet, FT-Transformer and TabPFN are not included, because of limited time and hardware.
- The tuning budget of 20 trials is small, especially for neural networks.
- In RQ4 the confidence intervals reach about ±0.07 F1 on Heart and Arrhythmia, so "not significant" does not mean "no effect".

# Conclusion

I reimplemented AMA and evaluated it in four ways. The paper's baselines reproduce almost completely, but AMA only partly: 5 of 16 configurations fall clearly below the published values, including two that the paper presents as its best. With equal tuning, AMA is not the best model on any of the five datasets. Its attention carries real information but is not reliable enough on its own: it misses important features in a nonlinear regression task and changes with the seed when features are correlated.

The wider lesson concerns evaluation. A simple baseline, the same tuning for every model and a suitable statistical test were enough to change the conclusion of a published comparison. Future work should add more datasets, include FT-Transformer and TabPFN, and compare with the authors' code if it becomes available.

# Declaration of LLM use {-}

**Tool.** This project used Claude Code (Anthropic) with the model Claude Opus 5.5, in December 2026.

**How it was used.** The assistant was used extensively, under the student's instructions:

- **Code:** it wrote most of the source code, the unit tests, and the scripts that build the figures and tables.
- **Experiments and analysis:** it ran the experiments on the student's computer, carried out the statistical analysis, and helped interpret the results.
- **Text and slides:** it drafted this report and the presentation, first in Vietnamese and then in English.
- **Transcription:** it copied the values of Tables II, V and VII from the paper into `configs/` and checked them against the PDF.


The numbers in the result tables are read from the experiment logs by code; the language model did not write them.

# References {-}

@refs

[1] V. Dentamaro, P. Giglio, D. Impedovo, G. Pirlo, and M. Di Ciano, “An interpretable adaptive multiscale attention deep neural network for tabular data,” *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 36, no. 4, pp. 6995–7009, 2025.

[2] V. Borisov et al., “Deep neural networks and tabular data: A survey,” *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 35, no. 6, pp. 7499–7519, 2024.

[3] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. KDD*, 2016, pp. 785–794.

[4] G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in *Proc. NeurIPS*, 2017.

[5] L. Prokhorenkova et al., “CatBoost: Unbiased boosting with categorical features,” in *Proc. NeurIPS*, 2018.

[6] L. Grinsztajn, E. Oyallon, and G. Varoquaux, “Why do tree-based models still outperform deep learning on typical tabular data?” in *Proc. NeurIPS Datasets and Benchmarks*, 2022.

[7] R. Shwartz-Ziv and A. Armon, “Tabular data: Deep learning is not all you need,” *Information Fusion*, vol. 81, pp. 84–90, 2022.

[8] Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, “Revisiting deep learning models for tabular data,” in *Proc. NeurIPS*, 2021.

[9] D. McElfresh et al., “When do neural nets outperform boosted trees on tabular data?” in *Proc. NeurIPS Datasets and Benchmarks*, 2023.

[10] J. Hu, L. Shen, and G. Sun, “Squeeze-and-excitation networks,” in *Proc. CVPR*, 2018, pp. 7132–7141.

[11] S. Ö. Arik and T. Pfister, “TabNet: Attentive interpretable tabular learning,” in *Proc. AAAI*, 2021, pp. 6679–6687.

[12] S. Jain and B. C. Wallace, “Attention is not explanation,” in *Proc. NAACL-HLT*, 2019, pp. 3543–3556.

[13] S. Wiegreffe and Y. Pinter, “Attention is not not explanation,” in *Proc. EMNLP-IJCNLP*, 2019, pp. 11–20.

[14] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in *Proc. NeurIPS*, 2017.

[15] S. M. Lundberg et al., “From local explanations to global understanding with explainable AI for trees,” *Nature Machine Intelligence*, vol. 2, pp. 56–67, 2020.

[16] L. Breiman, “Random forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001.

[17] V. Petsiuk, A. Das, and K. Saenko, “RISE: Randomized input sampling for explanation of black-box models,” in *Proc. BMVC*, 2018.

[18] S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” *Patterns*, vol. 4, no. 9, 2023.

[19] C. Ambroise and G. J. McLachlan, “Selection bias in gene extraction on the basis of microarray gene-expression data,” *PNAS*, vol. 99, no. 10, pp. 6562–6566, 2002.

[20] G. C. Cawley and N. L. C. Talbot, “On over-fitting in model selection and subsequent selection bias in performance evaluation,” *J. Mach. Learn. Res.*, vol. 11, pp. 2079–2107, 2010.

[21] J. L. Ba, J. R. Kiros, and G. E. Hinton, “Layer normalization,” arXiv:1607.06450, 2016.

[22] J. H. Friedman, “Multivariate adaptive regression splines,” *Annals of Statistics*, vol. 19, no. 1, pp. 1–67, 1991.

[23] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, “Optuna: A next-generation hyperparameter optimization framework,” in *Proc. KDD*, 2019, pp. 2623–2631.

[24] C. Nadeau and Y. Bengio, “Inference for the generalization error,” *Machine Learning*, vol. 52, pp. 239–281, 2003.

[25] J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” *J. Mach. Learn. Res.*, vol. 7, pp. 1–30, 2006.

@endrefs

# Appendix A. Search spaces and reproducibility {-}

@table search_spaces | Optuna search spaces in RQ2 (TPE sampler, 20 trials per outer fold). log: logarithmic scale. [#tab-space]

`README.md` lists the commands that regenerate every result. The fold split uses seed 42, and each repeat uses a different model seed. Hardware: Intel Core i7-11800H, 24 GB RAM, NVIDIA RTX 3050 Ti 4 GB (used for AMA on Arrhythmia). Exact library versions are in `requirements-lock.txt`.
