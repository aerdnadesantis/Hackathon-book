"""
decoding_tools.py -- functions for the decoding hackathon.

Usage in a notebook (from the day1/ or day2/ folder):

    import sys; sys.path.insert(0, "..")
    import decoding_tools as dt
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Average time series in consecutive time windows 
# ---------------------------------------------------------------------------
def average_time_windows(X, time, window_ms=20): ##### HELLO! I AM HERE!!!
    """Average the signal in consecutive, non-overlapping time windows.

    X : array, trials x features x time
    time : array, one value per time point, in ms

    Returns X_win (trials x features x windows) and the centre of each window (ms).
    """
    time = np.asarray(time, dtype=float)   # time as an array of decimal numbers
    starts = np.arange(time[0], time[-1] - window_ms + 1e-6, window_ms)   # start of each window
    X_win, centres = [], []    # two empty lists, filled in the loop
    for start in starts:    # one window at a time
        in_window = (time >= start) & (time < start + window_ms)   # True for the time points in this window
        X_win.append(X[:, :, in_window].mean(axis=2))    # mean over these points: trials x channels appended in a list
        centres.append(start + window_ms / 2)      # centre of the window (ms) in a list
    return np.stack(X_win, axis=2), np.array(centres)    # trials x channels x windows, and the centres in np array


# ---------------------------------------------------------------------------
# 3. Model and 10-fold cross-validation
# ---------------------------------------------------------------------------
def make_classifier():
    """Scaling followed by linear discriminant analysis (LDA)."""
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()) ##### HELLO! I AM HERE!!!

def decode_over_time(X, y, n_folds=10, groups=None, clf=None, scoring="accuracy",
                     random_state=0, n_jobs=None):
    """Cross-validated score (accuracy by default) in every time window.

    X : array, trials x features x time (fMRI with a single volume: trials x voxels x 1)
    y : array of 0/1 labels, one per trial
    groups : optional run number of each trial (fMRI or MEG). If given, each run in
        turn is the test set (leave-one-run-out) instead of 10-fold.
    clf : optional model; default is scaling + LDA (make_classifier()).
    scoring : what to compute: "accuracy" (default), "balanced_accuracy",
        or "roc_auc" (AUC).
    random_state : seed of the random split into folds; change it to get a
        different split (same value = same split = same result).
    n_jobs : number of processor cores to use; -1 = all cores, -2 = all but one.
        Default (None): 1 core. The folds are shared out between the cores.

    Returns an array with one score per time window.
    """
    # the classifier: scaling + LDA if none is given, e.g. clf=make_pipeline(StandardScaler(), SVC(kernel="linear"))
    clf = make_classifier() if clf is None else clf

    # how to split the trials into training and test sets
    if groups is None:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)#10-fold, same class proportions in each fold
    else:
        cv = LeaveOneGroupOut() # each run in turn is the test set. this is used when files contains runs (e.g., fmri and meg)

    # for each window k: cross-validation on X[:, :, k] (trials x features) -> one score per fold;
    # n_jobs: the folds of each window are computed at the same time on several cores
    scores = np.zeros(X.shape[2])      # one score per window, filled in the loop
    for k in range(X.shape[2]):        # one window at a time
        fold_scores = cross_val_score(clf, X[:, :, k], y, cv=cv, groups=groups,
                                      scoring=scoring, n_jobs=n_jobs)   # one score per fold
        scores[k] = fold_scores.mean()   # mean over the folds
    return scores

# ---------------------------------------------------------------------------
# 5. Statistics: cluster-based permutation test with sign flipping
# ---------------------------------------------------------------------------
def find_clusters(mask):
    """List of (start, stop) indices of runs of consecutive True values."""
    # mask: one True/False per time window (True = t above the threshold).
    # Example: [F, T, T, F, T, T, T, F] -> [(1, 3), (4, 7)]
    # Python counts from 0 and "stop" is one past the last window, so (1, 3) means windows 1 and 2
    # (MATLAB: windows 2 to 3).
    clusters, start = [], None # list here the cluster found start = start of the current 
    for i, m in enumerate(mask): # i = window number, m = True/False for that window
        if m and start is None:  # if m = True and start is still none then new cluster start
            start = i 
        if not m and start is not None: # end of the cluster false after a run of true
            clusters.append((start, i)) # store start and stop of the cluster
            start = None # initilize start
    if start is not None: # close a cluster still open at the last window
        clusters.append((start, len(mask)))
    return clusters


def cluster_permutation_test(scores, chance=0.5, n_permutations=10000, seed=0):
    """Is decoding above chance across participants, and when?

    scores : array, participants x time windows (e.g. accuracy)

    1. t-test against chance at every window (one-sided);
    2. clusters = consecutive windows with p < 0.05; cluster mass = sum of t-values;
    3. null distribution: randomly flip the sign of each participant's
       (score - chance) and keep the largest cluster mass each time
       (all possible flips if there are few participants);
    4. p-value of a cluster = proportion of flips with a cluster at least as large.

    Returns a dictionary with the clusters, their p-values, the null
    distribution and 'sig_mask' (True for windows in a significant cluster).
    """
     # participants x windows; subtract chance so that "no effect" = 0
    data = np.asarray(scores, dtype=float) - chance
    # number of participants and of windows (MATLAB: [n_sub, n_win] = size(data))
    n_sub, n_win = data.shape
    # t-value for p < 0.05, one-sided (we look for activity above chance level)
    threshold = stats.t.ppf(0.95, df=n_sub - 1)

    # one-sample t-test of every window against 0, across participants:
    # mean / standard error; ddof=1 divides by n - 1, like MATLAB's std
    def t_values(d):
        return d.mean(axis=0) / (d.std(axis=0, ddof=1) / np.sqrt(n_sub))

    # largest cluster mass in a row of t-values (0 if there is no cluster).
    # t[a:b].sum() = sum of the t-values of windows a to b-1 = mass of that cluster
    def max_mass(t):
        return max([t[a:b].sum() for a, b in find_clusters(t > threshold)], default=0.0)

    # observed t-value of every window
    t_obs = t_values(data)
    # observed clusters: runs of consecutive windows above the threshold
    clusters = find_clusters(t_obs > threshold)
     # mass of each observed cluster = sum of its t-values
    masses = [t_obs[a:b].sum() for a, b in clusters]

    # With 13 participants, all 2^13 = 8192 combinations are used (exact test).
    if 2 ** n_sub <= n_permutations:  # all possible sign flips
        # number i written in binary: bit s = 1 -> participant s keeps its sign, 0 -> flipped
        flips = np.array([[1 if (i >> s) & 1 else -1 for s in range(n_sub)] for i in range(2 ** n_sub)])
    else:
        # too many combinations: random signs (seed = same result every run)
        flips = np.random.default_rng(seed).choice([-1, 1], size=(n_permutations, n_sub))
         # first row = no flip (the observed data)
        flips[0] = 1

    # For each flip f: flip the sign of each participant's whole row of scores
    # (f[:, None] makes f participants x 1, so each sign multiplies all the windows of that
    # participant), recompute the t-values and keep the largest cluster mass.
    # A loop written on one line (MATLAB: a for loop filling null_max(p)).
    # note: each participant gets one sign, and that sign is applied to all of that participant’s windows.
    # (to preserve the time course)
    null_max = np.array([max_mass(t_values(data * f[:, None])) for f in flips])

    # p-value of each observed cluster = proportion of flips whose largest cluster is
    # at least as large
    cluster_p = [float(np.mean(null_max >= m)) for m in masses]
    # True for the windows of the significant clusters
    sig_mask = np.zeros(n_win, dtype=bool)# start with all False
    for (a, b), p in zip(clusters, cluster_p):
        if p < 0.05:
            sig_mask[a:b] = True
    return dict(t=t_obs, threshold=threshold, clusters=clusters, masses=masses,
                cluster_p=cluster_p, null_max=null_max, sig_mask=sig_mask)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot_decoding(time, scores, sig_mask=None, chance=0.5, ax=None, color="C3"):
    """Group mean +/- standard error over time; squares mark significant windows."""
    ax = plt.gca() if ax is None else ax # if a plot is already open drow in that plot. usuful if you want to plot within the same graph
    scores = np.atleast_2d(scores) # make sure that score is a 2D matrix. subject = row and time = column
    mean = scores.mean(axis=0) # average scores over subjects, single vector with average accuracy as a function of time 
    # standard error of the mean across participants (ddof = 1 = std of the sample / n-1)
    sem = scores.std(axis=0, ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else 0 * mean 
    ax.plot(time, mean, "o-", color=color, ms=4)
    ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.25, lw=0) # transparent shaded area
    ax.axhline(chance, color="k", ls="--", lw=1) # chance dashed line  
    # plot also significant clusters with squares (sig_mask = array of true/false values, one per time window)
    if sig_mask is not None and np.any(sig_mask): 
        # np.full(n, value) array where same value repeated n times
        ax.plot(np.asarray(time)[sig_mask], np.full(np.sum(sig_mask), chance - 0.04), "s", color=color)  
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Accuracy")
    return ax
