# Customer Review Sentiment Analysis — Version 3

## Objective alignment
The supplied Project Objective states:
- Business objective: extract sentiment from customer reviews on a product.
- Dataset: reviews should be scraped/extracted from e-commerce websites, preferably Amazon, focusing only on customer reviews.
- Acceptance criterion: deploy the sentiment-analysis result using RShiny, Streamlit, Flask, etc.
- Milestones: EDA → Model Building/Evaluation → Deployment → Final presentation.

The supplied `dataset.xlsx` is used for the current implementation. Its file contents do not independently prove its original e-commerce source, so source/provenance should be documented by the team before final submission.

## What Version 3 fixes
The previous version used phrase-specific rules. Version 3 removes those phrase-specific rules from the application.

The final NLP pipeline is:
1. Combine review title + body.
2. Negation-aware preprocessing (`not good` becomes a negation-marked feature).
3. Word TF-IDF with 1–3 grams.
4. Character TF-IDF with 3–5 grams.
5. Calibrated Linear SVM.
6. Confidence handling: if maximum class probability is below 0.55, the system reports Neutral rather than forcing a low-confidence Positive/Negative result.

## Why Neutral is used for low confidence
The project has three sentiment classes. Some reviews are mixed or ambiguous. The confidence policy reduces forced positive/negative predictions for uncertain cases. It is a design decision, not a claim that the model understands every review perfectly.

## Run

```cmd
pip install -r requirements.txt
python eda.py
python train_model.py
streamlit run app.py
```

## Test
Use `outputs/sanity_test_cases.csv` for simple validation examples.

## Evaluation
`outputs/model_comparison.csv` compares models.
`outputs/classification_report.txt` contains raw and confidence-calibrated evaluation.
`outputs/confusion_matrix.csv` contains the calibrated confusion matrix.

## Important
Do not claim 100% prediction accuracy. Report the measured test metrics from the evaluation files.
