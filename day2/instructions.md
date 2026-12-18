# Day 2: apply the pipeline to new data

Yesterday you followed the decoding pipeline on an EEG dataset. Today, in small groups, you
apply it **yourselves** to a new dataset (EEG, MEG, eye-tracking...) and present your results at the end
of the morning.

## Your task

1. **Get to know your dataset:** modality, number of participants, the two classes to decode,
   the number of trials per class.
2. **Open [the template](template.ipynb)**, save a copy under your group name and change the data
   folder in the first cell. Then, step by step, **write the code in the empty cell** and run the
   **check** cell below it: if it prints `OK`, go on to the next step. The variable names may
   differ from the Day 1 files (e.g. `lr_labels` instead of `labels`): look at them in step 1.

   Solutions: [the template solved on the Day 1 data](../solutions/day2_template_solution.ipynb),
   and [on the MEG data](../solutions/day2_template_solution_meg.ipynb) (with a topography).
3. **Look at the results:** the accuracy over time (or per participant for fMRI if there are no time points) and the
   statistics.
4. **If you have time: window width and classifiers.** Change the window width (`WINDOW_MS`,
   e.g. 30, 50, 60 ms). Does anything change? Then test other classifiers, by passing them to
   `dt.decode_over_time` with `clf=`:

   ```python
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler
   from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
   from sklearn.svm import SVC

   # shrinkage LDA
   clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
   acc = dt.decode_over_time(X, y, groups=groups, clf=clf)

   # linear SVM
   clf = make_pipeline(StandardScaler(), SVC(kernel="linear"))
   acc = dt.decode_over_time(X, y, groups=groups, clf=clf)
   ```
   
5. **Going further:** take a look at the extras, [06](../day1/06_extra_repeated_balanced.ipynb),
   [07](../day1/07_extra_unbalanced_classes.ipynb))
   and try to implement one of them with your data.
   Which one?

   Other ideas:
   - **Where is the effect?** EEG or MEG with sensor names (a `channels` variable in the files):
     plot the topography of the difference between the two classes, as at the end of
     [chapter 5](../day1/05_statistics.ipynb). For the MEG (CTF) sensors, see step 6 of the
     [MEG solution](../solutions/day2_template_solution_meg.ipynb).
6. **Prepare a few slides** for the end of the morning: dataset and question; result;
   interpretation (do you think there are confounding variables that might explain your decoding
   accuracy?).

**Stuck?**
The solved versions are in the **Solutions** section of the book (the `solutions` folder). Look
at them, then try again in your own notebook, or ask the organizers

## Checklist before trusting a result

| Check | Why |
|---|---|
| `data` has the **trials first** | scikit-learn expects one row per trial |
| One label per trial, in the same order as the trials | Otherwise the classifier learns from wrong labels |
| The two classes have about the same number of trials | Otherwise chance is not 50% |
| Accuracy is **at chance** where it should be (e.g. before the stimulus) | Above-chance decoding there usually means a mistake |
