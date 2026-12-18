# Restaurant Review Sentiment Classifier

This repository contains a text-classification pipeline for restaurant reviews and a small FastAPI service for making predictions.

## `main.ipynb`

- Uses a stratified train/test split so the two sentiment classes keep similar proportions in both sets.
- Uses TF-IDF features without removing stopwords, preserving sentiment cues such as “not” and “never.”
- Uses five-fold stratified cross-validation to compare Multinomial Naive Bayes, Logistic Regression, and LinearSVC while tuning TF-IDF n-grams, minimum document frequency, and model parameters.
- Reports the selected parameters and cross-validation macro F1, then evaluates the selected model on the held-out test set.
- Saves the best fitted pipeline to `model.joblib` with joblib. Run the notebook before starting the API if the model file does not exist or you want to retrain it.

## `app.py`

The FastAPI application loads `model.joblib` from the same directory as `app.py` when it starts. If the file is missing, startup fails with a message instructing you to run the training notebook.

The `POST /predict` endpoint accepts JSON with a `text` field:

```json
{
  "text": "The food was absolutely amazing and tasty"
}
```

It returns the numeric class (`1` for positive, `0` for negative) and its sentiment label:

```json
{
  "prediction": 1,
  "sentiment": "positive"
}
```

The request text must contain non-whitespace characters and be no longer than 5,000 characters. Invalid or blank input returns HTTP 422.

## Run the API

From the repository directory, install dependencies and start the service:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m uvicorn app:app --reload
```

The API listens at `http://127.0.0.1:8000`. FastAPI's interactive documentation is available at `http://127.0.0.1:8000/docs`.

## Validate with Newman

Newman runs Postman collections from the command line. Install it once if it is not already available:

```powershell
npm install --global newman
```

Keep the API running in one terminal. In a second terminal opened in the repository directory, run:

```powershell
newman run .\postman_collection.json
```

The included collection checks a positive review, a negative review, and blank input. The first two requests should return HTTP 200 with the expected prediction and sentiment; the blank review should return HTTP 422. Newman reports request and assertion totals and exits unsuccessfully if a check fails.

