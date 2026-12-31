# AirLoop: customer segments and a transparent churn-risk score

Task 3 of the EdVyro data analytics project pack.

**Start here:** `index.html` (published as the GitHub Pages site) explains the whole piece of work.

## Contents
- `index.html`: report page with the segments, rules, validation, edge cases and call plan
- `analysis.py`: reproducible analysis (rules, segments, validation, edge cases)
- `03_segmentation_risk_score.ipynb`: analysis notebook with outputs
- `risk_score_builder.xlsx`: rules, bands, validation and edge cases in workbook format
- `recommendation_memo.docx`: one-page recommendation memo
- `data/`: the three input files
- `outputs/`: generated tables and `results.json`

## Reproduce
```
pip install pandas numpy
python analysis.py
```
Running it twice gives identical files.

## Data
Fictional practice data from EdVyro. Not real customers.
