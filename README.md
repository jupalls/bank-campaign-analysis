# Bank marketing: comparing classifiers

Which clients will subscribe to a term deposit after a telephone marketing call? This project compares four classifiers (K-nearest neighbors, logistic regression, decision tree and support vector machine) on data from a Portuguese bank's direct marketing campaigns though phone calls.

**Notebook:** [notebooks/bank_marketing_classifier_comparison.ipynb](notebooks/bank_marketing_classifier_comparison.ipynb)

## Business problem
The bank sells long-term deposits by phone, and only about 11% of calls end in a sale. The goal is a model that ranks clients by their likelihood of subscribing, so the call center can reach most buyers with far fewer calls. In nut shell how to improve convrsion rate of deposits with far fewer calls. 

## Data
UCI Bank Marketing dataset (`data/bank-additional-full.csv`): 41,188 contacts from 17 campaigns run between May 2008 and November 2010, with 20 features covering client details, contact history and economic indicators. Source paper: [Moro, Laureano and Cortez (2011)](docs/CRISP-DM-BANK.pdf). 
Feature descriptions are in the following file:  `data/bank-additional-names.txt`.

## Approach
1. Cleaned the data (12 duplicates removed from dataset, `unknown` kept as a category, `pdays=999` found to be a mixed placeholder, so a "previously contacted" flag is built from `previous > 0` instead).
2. Explored the data with seaborn and ran chi-square and Mann–Whitney tests with effect sizes.
3. Excluded `duration` (phone call length), because it is only known after the call and determines the outcome.
4. Compared two feature sets: A) bank-client details only and B) extended (adds contact, campaign history and economic features).
5. Fit all four models with default settings, then tuned each with `GridSearchCV` and stratified 5-fold cross-validation.
6. Chose ROC-AUC as the main metric, because the classes are imbalanced (11% yes) and the business needs a ranked call list. Recall, precision, F1 and PR-AUC are reported alongside.

## Summary of findings
- Baseline: always predicting "no" is 88.7% accurate but finds no buyers, so accuracy is a poor yardstick here.
- Client details alone are weak: all tuned models reach only about 0.65 ROC-AUC.
- Contact, history and economic features help a lot: ROC-AUC rises to about 0.78–0.81 for every model. Cross-validated and test scores agree, so the results are stable.
- Model Recommendation : Tuned logistic regression on the extended features (cross validated ROC-AUC 0.79, test 0.80). It was within about 0.01–0.02 AUC of the decision tree and KNN, trains instantly and is easy to explain. SVM was the slowest by far (about 30 seconds versus under a second).
- Business impact: Top 10% of clients by model score subscribed at 50% (versus 11% overall), and the top 20% contained about 65% of all buyers.
- Who subscribes: Clients with a previous successful campaign (65%), students (31%), retirees (25%), clients aged 60 and over (about 40%) and cellular contacts (15% versus 5% for landline). 
Subscriptions are also concentrated in periods of low interest rates, and in March, September, October and December.

### Recommendations
Call in model-score order, re-contact past successes first, prioritize mobile numbers, rebalance volume away from low-yield months (especially May), tailor offers to students and clients 60 and over, and cap repeat attempts. Next steps are an A/B pilot, choosing the call cut-off from call cost versus deposit value, trying gradient boosting, and validating on later periods. The notebook covers these and the limitations in detail.

## Repository structure
```
├── README.md
├── requirements.txt
├── data/
│   ├── bank-additional-full.csv
│   └── bank-additional-names.txt
├── docs/
│   └── CRISP-DM-BANK.pdf
└── notebooks/
    └── bank_marketing_classifier_comparison.ipynb
```

