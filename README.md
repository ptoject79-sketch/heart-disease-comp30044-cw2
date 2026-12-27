# COMP 30044 CW2 — Essential code package

This repository contains the reproducible Python analysis, executed notebook, Cleveland CSV and saved Streamlit model for COMP 30044 CW2.

## Run the supplied app

Use Python 3.12. Open a terminal in this folder:

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The selected trained pipeline and its metadata are included, together with the two results files needed by the app. No training is required to launch it.

## Reproduce the complete experiment

```text
python src/train.py
```

This regenerates EDA plots, preprocessing outputs, hyperparameter results, fitted models and evaluation metrics. `src/common.py` and `src/baseline.py` are required imports. Preprocessing stays within training folds; the saved deployment model was fitted on 242 training records and evaluated on 61 holdout records.

## Dataset and actual AI history

The adopted `data/Cleveland_hd.csv` is supplied for offline reproduction. To re-download and verify its hash, run `python src/download_data.py`. `data/source_audit.json` is required for that check.

Source: https://www.kaggle.com/datasets/kingabzpro/heart-disease-from-cleveland . Original provenance: https://doi.org/10.24432/C52P4X . Kaggle metadata lists GPL 2; the original UCI record lists CC BY 4.0. The source notices are reported separately.

`evidence/ai_usage_log.json` preserves the actual initial instruction and assistant-authored refinement record used in Section 4.7. No extra screenshots or generated intermediate data are needed to execute the supplied code.


## Notebook

The supplementary Cleveland.ipynb contains executed cells and saved outputs. Open it in VS Code or Jupyter from this extracted project directory. To run it in a new Python 3.12 environment, install the requirements and ipykernel. Choose that environment as the notebook kernel and run all cells in order. The 44-candidate search repeats the training procedure. The final cells check the saved metrics and reproduce the training-record demonstration.
