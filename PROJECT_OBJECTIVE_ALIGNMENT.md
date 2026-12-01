# Project Objective Alignment

## Business Objective
Extract sentiment from customer reviews on a product.

## Data Set Requirement
The project objective requires customer reviews to be scraped/extracted from e-commerce websites, preferably Amazon, and says to focus only on customer reviews.

### Current status
The supplied Excel file contains 1,440 customer-review records with:
- title
- rating
- body

The Excel file itself does not contain provenance metadata proving that it was scraped from Amazon. Therefore, this project does NOT claim that the current Excel file was scraped from Amazon.

For the final project submission, the team should document the actual source and collection method used. If Amazon is used, comply with Amazon's current terms, robots rules, and applicable law. Do not bypass CAPTCHA, login controls, rate limits, or other access restrictions.

## Acceptance Criterion
The final sentiment-analysis system must be deployed. This project uses Streamlit.

## End-to-End Workflow

1. Collect/extract only customer review fields from an e-commerce source.
2. Store the review dataset.
3. Perform EDA.
4. Clean and preprocess review text.
5. Derive sentiment labels from rating:
   - 1–2: Negative
   - 3: Neutral
   - 4–5: Positive
6. Split data into train/test sets.
7. Convert text into TF-IDF features.
8. Train and compare NLP classification models.
9. Evaluate with accuracy, precision, recall, F1-score and confusion matrix.
10. Save the final model.
11. Deploy using Streamlit.
12. Test the deployed application with new customer reviews.

## Milestones from the supplied objective

- Kick off and Business Objective discussion: 17-09-2026
- EDA: 1 week, starting 24-09-2026
- Model Building/Evaluation: 1 week, starting 01-10-2026
- Deployment: 1 week, starting 08-10-2026
- Final presentation: 1 week, starting 15-10-2026

All documentation and R/Python code should be submitted before the final presentation according to the supplied project objective.
