# Cheat sheet: MATLAB --> Python

## Arrays (NumPy)

| MATLAB | Python | Note |
|---|---|---|
| `a(1)`, `a(end)` | `a[0]`, `a[-1]` | indexing starts at **0** |
| `a(2:5)` | `a[1:5]` | the stop index is **excluded** |
| `X(:, 3)` | `X[:, 2]` | |
| `size(X)` | `X.shape` | |
| `size(X, 1)` | `X.shape[0]` | |
| `numel(X)` | `X.size` | |
| `zeros(3, 4)`, `ones(3, 4)` | `np.zeros((3, 4))`, `np.ones((3, 4))` | note the double brackets |
| `rand(3, 4)`, `randn(3, 4)` | `np.random.rand(3, 4)`, `np.random.randn(3, 4)` | |
| `1:10` | `np.arange(1, 11)` | |
| `linspace(0, 1, 5)` | `np.linspace(0, 1, 5)` | |
| `mean(X, 1)` | `X.mean(axis=0)` | dimensions counted from 0 |
| `std(X, 0, 1)` | `X.std(axis=0, ddof=1)` | NumPy default is `ddof=0` |
| `permute(X, [3 1 2])` | `X.transpose(2, 0, 1)` | |
| `squeeze(X)` | `np.squeeze(X)` | |
| `reshape(X, 10, [])` | `X.reshape(10, -1)` | NumPy fills **row by row** (MATLAB column by column) |
| `[A, B]`, `[A; B]` | `np.hstack([A, B])`, `np.vstack([A, B])` | |
| `cat(3, A, B)` | `np.stack([A, B], axis=2)` | |
| `X'` | `X.T` | |
| `A * B` | `A @ B` | matrix product |
| `A .* B` | `A * B` | element-wise |
| `find(x > 0)` | `np.flatnonzero(x > 0)` | 0-based indices |
| `any(x)`, `all(x)` | `np.any(x)`, `np.all(x)` | |
| `isnan(x)` | `np.isnan(x)` | |
| `B = A` | `B = A.copy()` | `B = A` does **not** copy |
| `unique(x)` | `np.unique(x)` | |
| `histc` / counting | `np.bincount(x)` | counts of 0, 1, 2… |


```python

#np.array(...)
#Turns Python data (lists, lists of arrays) into a NumPy array. 
# If you give it a list of arrays with the same shape, it stacks them along a new first dimension.
np.array([1, 2, 3])                  # list -> array, shape (3,)
np.array([[1, 2], [3, 4]])           # list of lists -> 2-D array, shape (2, 2)

a = np.zeros((3, 75)); b = np.ones((3, 75))
np.array([a, b]).shape               # (2, 3, 75): new first dimension, one entry per array

#np.stack(arrays, axis=0)
# Stacks arrays of the same shape along a NEW dimension. 
# With axis=0 (the default), it’s the same as np.array on a list of arrays, 
# but you can choose where the new dimension goes:

np.stack([a, b]).shape               # (2, 3, 75): new dimension first (same as np.array)
np.stack([a, b], axis=2).shape       # (3, 75, 2): new dimension last

# np.concatenate(arrays, axis=0)
# Joins arrays along an EXISTING dimension. It adds no dimension, so the result is just longer:

np.concatenate([np.array([5, 1]), np.array([4, 2])])   # [5, 1, 4, 2], shape (4,)

np.concatenate([a, b]).shape          # (6, 75): rows of b added below those of a
np.concatenate([a, b], axis=1).shape  # (3, 150): columns of b added to the right

```

## Files

| MATLAB | Python |
|---|---|
| `load('f.mat')` | `scipy.io.loadmat('f.mat', simplify_cells=True)` → dictionary |
| `save('f.mat', 'a', 'b')` | `scipy.io.savemat('f.mat', {'a': a, 'b': b})` |
| `dir('data/*.mat')` | `sorted(Path('data').glob('*.mat'))` |
| `fullfile('data', 'f.mat')` | `Path('data') / 'f.mat'` |

## Control flow

```python
for i in range(10):          # i = 0, 1, ..., 9
    if x[i] > 0:
        print(i)
    elif x[i] == 0:
        pass                 # do nothing
    else:
        continue

def my_function(a, b=2):     # b has a default value
    return a + b, a * b      # several outputs -> s, p = my_function(3)
```

## scikit-learn: the essentials

| What | Code |
|---|---|
| Model: scaling + LDA | `clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())` |
| Train / predict | `clf.fit(X_train, y_train)`, then `clf.predict(X_test)` |
| 10 folds | `cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)` |
| 10-fold accuracy | `cross_val_score(clf, X, y, cv=cv)` → 10 accuracies; use `.mean()` |
| fMRI: each run as test set | `cross_val_score(clf, X, y, cv=LeaveOneGroupOut(), groups=run)` |
| Regularised LDA | `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")` |

**X** is always **trials × features** for one time window (one row per trial); **y** has one
label (0 or 1) per trial.

## Functions (`decoding_tools.py`)

```python
import sys; sys.path.insert(0, "..")
import decoding_tools as dt

X_win, win_time = dt.average_time_windows(data, time, window_ms=100)
acc = dt.decode_over_time(X_win, y, n_folds=10)                  # one accuracy per window
auc = dt.decode_over_time(X_win, y, scoring="roc_auc", n_jobs=-1) # AUC, using all processor cores
acc = dt.decode_over_time(X_win, y, groups=run, clf=clf)         # runs: leave-one-run-out; your own classifier
result = dt.cluster_permutation_test(accuracy, chance=0.5)       # accuracy: participants x windows
dt.plot_decoding(win_time, accuracy, sig_mask=result["sig_mask"])
```

## Topographies with MNE (chapter 5)

Plot the **data** (difference between the classes).
`values` has one number per sensor, e.g. the group mean of class 1 minus class 0 in one period.

```python
import mne

# EEG, standard 10-20 names (as in the Day 1 data)
chans = [str(c) for c in mat["channels"]]                              # names, same order as data
info = mne.create_info(chans, sfreq=1000, ch_types="eeg")
info.set_montage("standard_1020", match_case=False)                     
mne.viz.plot_topomap(values, info, cmap="RdBu_r", contours=0)

# MEG, CTF 275 system: sensor names only (e.g. 'MLC11'), positions from MNE's built-in layout
layout = mne.channels.read_layout("CTF-275")
layout_names = [n.split("-")[0] for n in layout.names]                 # "MLC11-2622" -> "MLC11"
centres = layout.pos[:, :2] + layout.pos[:, 2:] / 2
pos = np.array([centres[layout_names.index(c)] for c in chans])
pos = (pos - pos.mean(axis=0)) / np.abs(pos - pos.mean(axis=0)).max() * 0.085   # fit inside the head
mne.viz.plot_topomap(values, pos, sphere=0.095, cmap="RdBu_r", contours=0, sensors=False)
```

## Common errors

| Error | Likely cause |
|---|---|
| `IndexError: index 15 is out of bounds` | 0-based indexing: the last of 15 elements is `[14]` |
| `ValueError: Found input variables with inconsistent numbers of samples` | `X` and `y` do not have the same number of trials, or `X` is not trials-first |
| `ValueError: Found array with dim 3. Estimator expected <= 2` | You gave the classifier trials x channels x time: select one time window `X[:, :, k]` |
| `IndentationError` | Mixed or missing indentation in a loop / function |
| `ModuleNotFoundError: decoding_tools` | Run `sys.path.insert(0, "..")` first and open the notebook from `day1/` or `day2/` |
