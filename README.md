# Will the Clothing Item Fit? Predicting Fit on RentTheRunway

CSE 158/258 Assignment 2: predicting whether a renter will report a garment as **small**, **fit**, or **large**, using the RentTheRunway clothing fit dataset.

**Presentation site:** https://&lt;m1chun;.github.io/rtr-fit-prediction/

## Summary

| | |
|---|---|
| **Task** | 3-class ordinal prediction (small / fit / large) for a (user, item, size) rental |
| **Data** | RentTheRunway clothing fit data (Misra et al., 2018) |
| **Main metric** | Macro-F1 (about 74% of rentals are "fit," so accuracy is misleading) |
| **Best fair model** | Ordinal latent factor model using item bias + size offsets: **macro-F1 0.551** (vs. 0.283 for the majority baseline) |

### Key findings
1. **Fit is mostly about the item.** A single learned item bias beats every logistic regression model.
2. **User terms overfit.** Most users have very few rentals, so adding user biases lowered macro-F1 (0.551 → 0.536). New users score as well as returning ones.
3. **The number of latent factors doesn't matter** (k = 1 ≈ k = 10). Fit is essentially one-dimensional: too small ↔ too large.
4. **Review text leaks the label.** Text models reach macro-F1 0.668, but reviews are written after the rental and often say "runs small," so they can't be used to choose a size.

### Validation results

| Model | Accuracy | Macro-F1 | MAE |
|---|---|---|---|
| Majority (always "fit") | 0.739 | 0.283 | 0.261 |
| Logistic regression (balanced) | 0.354 | 0.333 | 0.711 |
| Logistic regression + history (balanced) | 0.524 | 0.480 | 0.496 |
| Ordinal LFM (full) | 0.687 | 0.536 | 0.320 |
| **LFM: item + size** | **0.686** | **0.551** | **0.321** |
| Text + history ⚠ leaky | 0.745 | 0.668 | 0.268 |

MAE is computed on labels coded −1 / 0 / +1, so predicting "small" for a "large" rental counts as an error of 2. Final test-set results are in the notebook and on the presentation site.

## Repository structure

```
├── index.html        # presentation site (GitHub Pages)
├── figures/          # plots exported from the notebook
├── workbook.html     # notebook exported as HTML
├── workbook.ipynb    # source notebook
└── README.md
```

## Reproducing

1. Download `renttherunway_final_data.json.gz` from the [UCSD recommender systems datasets page](https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit) and place it next to the notebook.
2. Install the dependencies:
   ```bash
   pip install numpy pandas scikit-learn matplotlib jupyter
   ```
3. Run `workbook.ipynb` from top to bottom. All splits use `SEED = 42`, so results are reproducible.

### Method notes
- Missing or impossible measurements are set to missing and filled with **training-set** medians, plus a 0/1 "was missing" flag.
- 5% of users are held out entirely as a **cold-start** test set. The remaining rows are split 80 / 10 / 10 into train / validation / test.
- Item and user history features use **out-of-fold** target encoding, so a row never sees its own label.
- Ordinal cutoffs and hyperparameters are tuned on validation. The test set is evaluated once, at the end.

## References

- Misra, R., Wan, M., & McAuley, J. (2018). *Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces.* RecSys.
- Sembium, V., Rastogi, R., Saroop, A., & Merugu, S. (2017). *Recommending Product Sizes to Customers.* RecSys.

## Team

- Margot Nissen and Mieko Chun
