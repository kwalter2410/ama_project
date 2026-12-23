"""Build docs/slides.pptx (at most 15 slides): python report/build_slides.py && python tools/render.py docs/slides.pptx <image_folder>

The RQ2 table and the deletion table are read from results/. Every slide has a script in its Notes.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "report")]
from slidekit import BLUE, INK, MUTED, NAVY, ORANGE, WHITE, Deck, rgb  # noqa: E402

RES = ROOT / "results"
D = Deck()
RQ = {1: 'Does a new implementation reach the published F1?', 2: 'Where does AMA stand when every model is tuned?', 3: 'Does attention point to the features that matter?', 4: 'How much does each part of the model help?'}


def ask(s, n):
    """Repeat research question n under the slide title, so the audience keeps it in mind."""
    D.text(s, .6, 1.0, .75, .4, f"RQ{n}", 16, ORANGE, bold=True, anchor="m")
    D.text(s, 1.3, 1.0, 11.4, .4, RQ[n], 16, MUTED, anchor="m")

# ------------------------------------------------------------------ 1-4: title, context, model, questions
s = D.dark("Revisiting Adaptive Multiscale Attention for Tabular Data",
           ["Reproducibility, fair benchmarking, and faithfulness of attention", "Dinh Ha Khang  |  Student ID: 1156057  |  December 2026"], """
Hello everyone. My name is Dinh Ha Khang, and this is my final project for CS531 Data Science. At the midterm I presented the AMA paper. Today I show what happened when I rebuilt the model myself and tested whether the paper's claims hold.
""")
D.text(s, .9, .9, 11.5, .6, "CS531 DATA SCIENCE  ·  FINAL PROJECT REPORT", 20, ORANGE, bold=True)
D.text(s, .9, 6.1, 11.5, .8, "Reproduction study of: V. Dentamaro et al., “An interpretable adaptive multiscale attention deep neural network for tabular data,” IEEE TNNLS, 36(4), 2025.", 16, "CADCFC")

s = D.slide("This project rebuilds a published model and tests its claims", """
Let me first explain what this project is about. In data science, most real data is tabular: a table where each row is, for example, a patient, and each column is a measurement. On this kind of data, tree ensembles such as XGBoost usually beat deep learning. The paper I studied appeared in IEEE TNNLS in 2025. It proposes AMA, which stands for Adaptive Multiscale Attention. AMA is a neural network that learns a weight for every feature, so it claims to be accurate and to explain itself at the same time. I did not have the authors' code. So my project is a reproducibility study: I implemented AMA again in PyTorch from the description in the paper, and then I tested its claims with a fair protocol.
""")
for i, (h, b) in enumerate([("The problem", ["**Tabular data**: rows are patients, columns are measurements.", "The most common data in practice. Tree ensembles such as XGBoost usually beat deep learning on it [2]."]),
                            ("The paper [1]", ["**AMA**, Adaptive Multiscale Attention (IEEE TNNLS, 2025).", "A neural network that learns one weight per feature, so it claims to be accurate **and** to explain itself."]),
                            ("My project", ["**A reproducibility study.** Without the authors' code, I implemented AMA again in PyTorch from the paper.", "Then I tested its two claims with a fair protocol."])]):
    x = .6 + i * 4.1
    D.card(s, x, 2.0, 3.9, 3.8, h, b, size=20, head_size=24)
    if i < 2:
        D.text(s, x + 3.88, 3.6, .26, .6, "›", 40, ORANGE, bold=True, align="c", anchor="m")

s = D.slide("AMA weights each feature with parallel attention branches", """
Here is how AMA works. You can think of it as a filter in front of a small neural network. The filter decides how much of each feature goes through. It works in three steps, shown in the three boxes.

Step one: the branches. Each branch first compresses the input into fewer numbers, and then expands it back. At the end, a sigmoid gives one weight between zero and one for every feature. Close to one means the feature is important. Close to zero means it is ignored. AMA uses several branches, about the square root of the number of features. Each branch compresses by a different amount, like looking at a photo at different zoom levels. This is why the model is called multiscale.

Step two: the weights of all branches are merged into one vector, normalised with LayerNorm, and multiplied with the input, feature by feature. The result is called W l z. This is where the paper reads its attention. Note that W l z is a weight times an input value, so it is not a pure attention weight. After that, a trainable layer called TrA mixes the features, and two dense layers make the prediction.

Step three: the paper averages the size of W l z over all samples and uses it to rank the features. This ranking is the explanation, and it is what I test in RQ3.

So the paper makes two claims: AMA has the best or nearly the best F1, and its attention explains the model.
""")
D.pic(s, "diagram_ama.png", .6, 1.2, 12.1, 2.5, "Diagram of the AMA architecture")
for i, (lab, eq, body) in enumerate([
        ("1  Each branch", "s_{i} = σ(Dense(ELU(Dense(x))))", "One weight between 0 and 1 for every feature. About √f branches, each compressing differently."),
        ("2  Weighted input", "W_{lz} = LN(merge(s_{1}, …, s_{n})) ⊙ x", "Branches merged, normalised, multiplied with the input. The paper reads attention here."),
        ("3  Feature importance", "ϱ_{j} = mean |W_{lz, j}|", "Averaged over all samples. The paper ranks features with it; RQ3 tests this ranking.")]):
    x = .6 + i * 4.1
    D.text(s, x, 3.85, 3.9, .35, lab, 15, ORANGE, bold=True)
    D.card(s, x, 4.25, 3.9, 1.8, eq, body, size=15, head_size=19)
D.text(s, .6, 6.3, 12.1, .5, "**The paper's claims:** (1) best or close to best F1 on 7 classification tasks; (2) attention explains the model without another method.", 16)

s = D.slide("Four open questions, and what this project contributes", """
Why did I choose this topic? When I read the paper closely, I found four problems in how it was evaluated. First, the baseline models used default settings, without any tuning. Second, there was no statistical test, so we cannot tell whether a small gap is real or just noise. Third, the data was normalised before it was split into training and test sets, which can leak information from the test set. Fourth, the explanation was only shown as plots, and never checked against a known answer.

So I ask four questions. RQ1: if I build AMA again, do I get the same F1 as the paper? RQ2: who wins when every model is tuned in the same way? RQ3: does the attention point to the features that really matter? RQ4: which parts of the model really help?

The right column shows what this project contributes for each question. For RQ1, an independent implementation in PyTorch, a careful evaluation, and a short proof that two merge options are the same. For RQ2, a fair benchmark with nested cross-validation and statistical tests. For RQ3, synthetic data where we know the truly important features. For RQ4, I remove one part of the model at a time and see how much the score changes.
""")
D.text(s, .6, 1.3, 12.1, .5, "The paper: default baselines, no statistical test, normalisation before splitting, unchecked explanations.", 17, MUTED)
D.text(s, 2.1, 2.0, 4.9, .4, "Question", 16, MUTED, bold=True)
D.text(s, 7.3, 2.0, 5.4, .4, "What this project contributes", 16, MUTED, bold=True)
for i, (h, q, c) in enumerate([
        ("RQ1", "**Reproduction.** Does a new implementation reach the published F1?", "An independent PyTorch implementation, 10-fold CV repeated 10 times, and a proof that add = avg."),
        ("RQ2", "**Fair benchmark.** Where does AMA stand when every model is tuned?", "Nested cross-validation with the same tuning budget for 9 models, and statistical tests."),
        ("RQ3", "**Faithfulness.** Does attention point to the features that matter?", "Synthetic data with known important features, and deletion curves on real data."),
        ("RQ4", "**Removing parts.** How much does each part of the model help?", "Each part removed in turn, the merge types compared, and both initialisations of W_t tested.")]):
    y = 2.5 + i * 1.1
    D.card(s, .6, y, 1.25, .95, h, "", NAVY, head_size=22, head_color=WHITE, anchor="m")
    D.text(s, 2.1, y, 4.9, .95, q, 17, anchor="m")
    D.card(s, 7.15, y, 5.55, .95, "", "")
    D.text(s, 7.37, y, 5.1, .95, c, 16, anchor="m")

# ------------------------------------------------------------------ 5-6: data and protocol
s = D.slide("Five real datasets, plus synthetic data with known answers", """
The first four datasets are medical and come from the paper. I added California Housing for regression and for size. Arrhythmia is the hardest: 452 samples, 261 features, 13 classes. Heart and Arrhythmia are strongly imbalanced, so I use weighted F1. On real data we never know which features truly matter, so I also generated four datasets where 5 of 20 features decide the answer. One of them contains noisy copies that correlate with the true features but do not cause the target.
""")
D.table(s, .6, 1.5, 12.1, ["Dataset", "Samples", "Features", "Classes", "Largest / smallest class"], [
    ["Breast Cancer", "569", "30", "2", "1.7"], ["Heart Disease", "303", "13", "5", "12.6"],
    ["Diabetic Retinopathy", "1,151", "19", "2", "1.1"], ["Arrhythmia", "452", "261", "13", "122.5"],
    ["California Housing", "20,640", "8", "regression", "–"]], [3, 1.5, 1.5, 1.6, 2.2], 18, .48)
D.card(s, .6, 4.75, 12.1, 1.95, "Four synthetic sets: 2,000 samples, 20 features, 5 that matter",
       ["Linear; Friedman classification; Friedman regression; and correlated copies (ρ ≈ 0.95) that do not cause the target.",
        "Picking 5 features at random gives precision@5 = 0.25."], size=18)

s = D.slide("Nested cross-validation separates tuning from scoring", """
For the fair benchmark I use nested cross-validation. Please read the figure in three steps. Step one, the outer loop, is for scoring. The data is cut into five parts. In each round, one part, in orange, is the test set, and it is locked away. Step two, the inner loop, is for tuning. Only the blue part is cut again into three parts, and Optuna tries 20 settings on them. Step three: the best setting is trained on the whole blue part and scored once on the orange part. This is repeated for five rounds, and the final score is the mean. Preprocessing is also fitted on the blue part only, so there is no leakage. Every model gets the same budget, including AMA. If I tuned only the baselines, I would make the paper's mistake in the other direction.
""")
D.pic(s, "diagram_nested_cv.png", .6, 1.2, 12.1, 4.6, "Diagram of nested cross-validation")
D.text(s, .6, 6.1, 12.1, .5, "**Same budget for all models, including AMA.** Tests: Nadeau–Bengio [4], Friedman–Nemenyi [5]. Tuning: Optuna [6].", 16)

# ------------------------------------------------------------------ 7: RQ1
s = D.slide("RQ1: The baselines reproduce, AMA scores below the paper", """
For each model and dataset I compare two numbers. The orange dot is the F1 printed in the paper. The blue dot is the F1 I get when I run the same model again, and the blue line is its 95 percent interval. If the orange dot lies on the blue line, the result is reproduced. For the baselines this is almost always the case, so my data and metric are correct. For AMA, the orange dot is often to the right of my line: the paper reports a higher F1 than I get, by 0.024 on average. The bold numbers show the largest gaps, up to 0.08 on Arrhythmia. I do not claim the authors made a mistake: I do not have their code, and one detail may differ. What I can exclude is data leakage. I copied the leaky procedure on purpose, and F1 changed by at most 0.003. One more finding: the add and avg merges are mathematically the same model, because LayerNorm removes the factor one over n. Yet the paper reports a gap of 0.060 between them, so differences of that size in the paper are noise.
""")
ask(s, 1)
D.pic(s, "slide_rq1_pairs.png", .4, 1.45, 8.6, 5.45, "F1 printed in the paper and F1 of the rerun with 95% interval, per model and dataset")
for i, (h, b) in enumerate([("Inside our 95% interval", "Baselines: **22/24**   AMA: **11/16**"),
                            ("Cause unknown", "No original code. Some details had to be inferred."),
                            ("Not data leakage", "The leaky protocol changes F1 by at most 0.003."),
                            ("The paper's 0.060 is noise", "Add and avg are one model, yet the paper reports a 0.060 gap.")]):
    D.card(s, 9.2, 1.4 + i * 1.35, 3.5, 1.22, h, b, size=15, head_size=17)

# ------------------------------------------------------------------ 8-9: RQ2
sc = pd.read_csv(RES / "rq2_scores.csv", index_col=0)
rk = pd.read_csv(RES / "rq2_ranks.csv", index_col=0).avg.sort_values()
COL = ["breast_cancer", "heart_disease", "diabetic_retinopathy", "arrhythmia", "california_housing"]
s = D.slide("RQ2: AMA is not the best model on any dataset", """
Here every model is tuned. Bold is the best in each column. On the three small datasets, simple models win: Logistic Regression, SVM and MLP. On the other two, CatBoost wins. Tuned AMA has an average rank of 6.0 out of nine. Notice Logistic Regression: it is the simplest model, it is missing from the paper, and it has the second best average rank.
""")
ask(s, 2)
best = sc.idxmax()
rows = [[m] + [("**%.3f**" if best[c] == m else "%.3f") % abs(sc.loc[m, c]) for c in COL] + [f"{rk[m]:.1f}"] for m in rk.index]
D.table(s, .6, 1.5, 12.1, ["Model", "Breast Cancer", "Heart", "Diabetic Ret.", "Arrhythmia", "California (MAE ↓)", "Avg. rank"], rows,
        [2.5, 1.7, 1.4, 1.7, 1.6, 2.1, 1.2], 17, .45, [i for i, m in enumerate(rk.index) if m.startswith("AMA")])
D.text(s, .6, 6.2, 11.2, .7, "Weighted F1, nested cross-validation with 5 outer folds. AMA-add (default) uses the paper's configuration without tuning.", 14, MUTED)

s = D.slide("RQ2: Five datasets are too few for an overall ranking", """
This slide is the statistical test, which the paper does not have. It tells us whether a gap between models is real or just chance. The Friedman test gives p equal to 0.21, above 0.05, so the black bar joins all nine models in one group. This does not mean they are equal: five datasets are simply not enough to rank nine models. The clear case is the California Housing dataset: AMA has 32 percent more error than CatBoost, with p below 0.001. And tuning matters: SVM on Arrhythmia gains 0.127.
""")
ask(s, 2)
D.pic(s, "rq2_cd_diagram.png", .6, 1.45, 12.1, 3.4, "Critical difference diagram of 9 models over 5 datasets")
for i, (h, b) in enumerate([("Friedman p = 0.21", "Not enough evidence for a ranking. This does not mean the models are equal."),
                            ("California Housing dataset", "The clear case: AMA's error is 32% higher than CatBoost's (p < 0.001)."),
                            ("Tuning matters", "SVM on Arrhythmia: +0.127. AMA gains too, and prefers the concat merge.")]):
    D.card(s, .6 + i * 4.1, 4.95, 3.9, 1.85, h, b, size=16, head_size=18)

# ------------------------------------------------------------------ 10-12: RQ3
s = D.slide("RQ3: Attention finds real features, but not reliably", """
On real data nobody knows which features truly matter, so an explanation cannot be checked. So I built synthetic data with a known answer: 20 features, and only 5 of them drive the target. Then I count how many of those 5 each method puts in its top five. This is precision at five, and random guessing gives 0.25. To judge attention, I compare it with permutation importance on the same AMA model. Attention always beats random. But in the last group, permutation finds all five true features and attention only 0.62. So the model learned the right features, but attention does not show them. And when features have near copies, 36 percent of attention's top five are copies.
""")
ask(s, 3)
D.pic(s, "slide_truth.png", .6, 1.5, 8.6, 5.1, "Precision@5 of attention, permutation and SHAP on four synthetic sets")
D.card(s, 9.4, 1.6, 3.3, 2.3, "Same model, two answers", "Friedman regression: attention 0.62, permutation 1.00.", size=18, head_size=18)
D.card(s, 9.4, 4.1, 3.3, 2.0, "What it means", "The model learned the right features. Attention misreports them.", size=18, head_size=18)

dl = pd.read_csv(RES / "rq3_deletion_auc.csv").set_index(["model", "dataset"]).loc["AMA-add"]
s = D.slide("RQ3: Attention points to the features AMA uses, except in regression", """
Now real data, where there is no known answer. I take one trained AMA model, remove its features one by one, most important first, and watch the F1. If the ranking is right, the model should fail quickly. On Breast Cancer, removing features in attention's order drops the F1 much faster than a random order: the area under the curve is 0.72 against 0.88, and a smaller area is better. The table gives this area for every dataset. Attention beats permutation on all four classification datasets, but loses on the two regression ones.
""")
ask(s, 3)
D.pic(s, "slide_deletion.png", .5, 1.5, 6.5, 4.92, "Deletion curve of AMA on Breast Cancer: attention order against random order")
nm = dict(breast_cancer="Breast Cancer", heart_disease="Heart", diabetic_retinopathy="Diabetic Ret.", arrhythmia="Arrhythmia", california_housing="California (regr.)", synth_friedman_reg="Friedman (regr.)")
rows = []
for k, n in nm.items():
    r = dl.loc[k]
    a, b = r["attention"], r["permutation"]
    rows.append([n, f"**{a:.3f}**" if a < b else f"{a:.3f}", f"**{b:.3f}**" if b < a else f"{b:.3f}", f"{r['random']:.3f}"])
D.table(s, 7.25, 1.6, 5.5, ["Dataset", "Attention", "Permutation", "Random"], rows, [2.05, 1.1, 1.3, 1.05], 15, .5)
D.text(s, 7.25, 5.3, 5.5, 1.0, "Area under the deletion curve of AMA-add, mean of 10 seeds. **Lower is better**; bold marks the lower of attention and permutation.", 14, MUTED)

# ------------------------------------------------------------------ 12-13: RQ4, conclusion and references
s = D.slide("RQ4: Excitation helps on large data, TrA does not help", """
Each dot shows the change when one part is removed. Left of zero means worse. Removing excitation clearly hurts only on California. On the small datasets it goes both ways and is not significant. Removing the trainable attention layer changes almost nothing, while the paper reports a gain of 0.087 on Arrhythmia. One caution: the intervals on Heart and Arrhythmia are wide, so not significant does not mean no effect. The Hadamard merge multiplies 17 numbers below one, so attention collapses onto about 5 of 261 features.
""")
ask(s, 4)
D.pic(s, "slide_ablation.png", .6, 1.5, 12.1, 4.0, "Change in score without excitation and without TrA on five datasets")
D.text(s, .6, 5.6, 12.1, 1.3, ["Bars: 95% confidence interval. * and orange: significant after Holm correction.",
                               "**TrA:** the paper reports +0.087 F1 on Arrhythmia; we see no benefit.",
                               "**Hadamard merge:** attention collapses onto about 5 of 261 features (add: about 213)."], 16, gap=5)

s = D.slide("Conclusion: AMA does not win when the comparison is fair", """
To conclude, here are the answers to my four questions. First, the baselines reproduce, but AMA only partly: it scores 0.024 below the paper on average. Second, when every model is tuned in the same way, AMA is not the best on any of the five datasets. Third, attention is better than random, but it can miss features that the model really uses. Fourth, excitation helps only on the largest dataset, and the trainable attention layer shows no benefit. Three things to take away: tune every model with the same budget, check attention with another method, and always try a simple model first. My work has limits: no original code, only five datasets, and a small tuning budget. Some of my own suspicions were also wrong: leakage did not matter, and the contradictory initialisation did not matter. I used an LLM assistant, Claude Code with the model Claude Opus 5.5. It wrote most of the code, ran the experiments, and drafted the report and these slides. The report declares this in detail. The main references are at the bottom, and the full list is in the report. Thank you. I am happy to take questions.
""")
for i, (h, b) in enumerate([("RQ1", "Baselines reproduce (22/24), AMA only partly (11/16): 0.024 F1 below the paper on average."),
                            ("RQ2", "After equal tuning, AMA is best on 0 of 5 datasets (average rank 6.0 of 9)."),
                            ("RQ3", "Attention beats random, but can miss features the model uses (0.62 vs 1.00)."),
                            ("RQ4", "Excitation helps only on the largest dataset; TrA shows no benefit.")]):
    y = 1.4 + i * .86
    D.card(s, .6, y, 1.1, .76, h, "", NAVY, head_size=20, head_color=WHITE, anchor="m")
    D.text(s, 1.95, y, 6.3, .76, b, 17, anchor="m")
D.card(s, 8.6, 1.4, 4.1, 1.9, "Take away", ["Tune every model with the same budget.", "Check attention with another method.",
                                             "Try a simple model first."], size=15, head_size=18)
D.card(s, 8.6, 3.42, 4.1, 1.45, "LLM use (declared in the report)", "Claude Code (Anthropic), model Claude Opus 5.5: code, experiments, drafts of report and slides.", size=14, head_size=16)
D.text(s, .6, 4.98, 11.2, 1.95, ["**References** (full list of 25 in the final report)",
    "[1] V. Dentamaro et al., “An interpretable adaptive multiscale attention deep neural network for tabular data,” IEEE TNNLS, 36(4), 2025.",
    "[2] L. Grinsztajn, E. Oyallon, G. Varoquaux, “Why do tree-based models still outperform deep learning on typical tabular data?” NeurIPS, 2022.",
    "[3] S. Jain, B. C. Wallace, “Attention is not explanation,” NAACL-HLT, 2019.",
    "[4] C. Nadeau, Y. Bengio, “Inference for the generalization error,” Machine Learning, 52, 2003.",
    "[5] J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” JMLR, 7, 2006.",
    "[6] T. Akiba et al., “Optuna: A next-generation hyperparameter optimization framework,” KDD, 2019."], 12, MUTED, gap=2)

# transition sentences, spoken at the end of each slide
NEXT = [
    "First, let me explain what this project is about.",
    "Let me briefly show how AMA works.",
    "But how strong is the evidence for these two claims?",
    "To answer these questions, I first need suitable data.",
    "Now, how do I compare the models fairly?",
    "Let us look at the first question: reproduction.",
    "Next, the fair comparison.",
    "Is this difference statistically significant?",
    "So much for performance. Now the second claim: the explanation.",
    "That was a comparison with the known answer. What about real data?",
    "Finally, which parts of the model really help?",
    "Let me conclude.",
    "",
]
for sl, t in zip(D.p.slides, NEXT, strict=True):
    if t:
        sl.notes_slide.notes_text_frame.text += "\n\n" + t

out = ROOT / "docs" / "slides.pptx"
D.p.core_properties.title, D.p.core_properties.author = "Revisiting Adaptive Multiscale Attention for Tabular Data", ""
assert D.n <= 15, D.n
D.save(out)
print(out.name, D.n, "slides")
