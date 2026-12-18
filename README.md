# Decoding brain signals with machine learning: a Python tutorial with EEG data

Teaching material for a two-day hackathon on multivariate decoding of brain signals
(EEG, MEG, fMRI) with Python and scikit-learn, developed within the European project
CODE (COnfident DEcisions).

The Jupyter notebooks go through the full pipeline (data preparation, LDA with
cross-validation, cluster-based permutation tests) on the EEG data of Desantis et al. (2020).
These data were used as an example to show the pipeline. The students then applied it to
decode data they had collected themselves (not included).

## Contents
- `day1/`: the tutorial (chapters 0–5, to run in order) and extra chapters
- `day2/`: instructions and a template notebook to apply the pipeline to other datasets
- `decoding_tools.py`: helper functions used in the notebooks
- `data/`: preprocessed EEG data of the 13 participants (`sub-01.mat` to `sub-13.mat`:
  trials x channels x time; labels 1 = left target, 2 = right target).
  Full dataset on OSF: https://osf.io/ge7jh/

## How to use
Install the software as described in `setup_instructions.docx`, then open `day1/` in JupyterLab and run
the notebooks in order.

## License
- Code (notebooks and `decoding_tools.py`): MIT License (see `LICENSE`).
- Data (`data/`) and text: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
  If you use the data, please cite Desantis et al. (2020), https://doi.org/10.3389/fnhum.2020.570419

## Funding
This material was developed within the project CODE (COnfident DEcisions), which has received
funding from the European Union's Horizon Europe research and innovation programme under the
Marie Skłodowska-Curie grant agreement No 101119647, https://doi.org/10.3030/101119647
