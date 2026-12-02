# Phishing Email Detection Model

A beginner-friendly machine learning project that classifies email text as **Phishing** or **Safe** using Scikit-learn.

## Features
- Trains on a labelled CSV dataset containing phishing and legitimate-style email examples.
- Extracts URL count, suspicious keyword count, urgent-language and credential-request indicators.
- Uses TF-IDF text features and Logistic Regression.
- Prints test accuracy and a classification report.
- Generates a confusion matrix image and a trained model.
- Includes a simple Streamlit interface for testing an email.

## Project structure
```text
phishing_email_detection/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/emails.csv
└── models/  (created after training)
```

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Clone or download this repository.
3. Open Command Prompt in the project folder.
4. Create and activate a virtual environment:

```bash
python -m venv venv
venv\\Scripts\\activate
```

5. Install packages:

```bash
pip install -r requirements.txt
```

## Train the model
```bash
python train_model.py
```
This creates `models/phishing_model.joblib` and `confusion_matrix.png`, and prints accuracy, a classification report, and the confusion matrix.

## Run the web app
After training, run:

```bash
streamlit run app.py
```
Open the local address shown in the terminal (usually http://localhost:8501).

## Dataset note
`data/emails.csv` is a small synthetic teaching dataset created for demonstrating the full workflow. It is not a representative real-world email corpus. The accuracy shown is only a test result on this small sample and must not be presented as real-world performance. For a stronger academic evaluation, replace it with a properly licensed, larger, real labelled dataset and use a separate untouched test set.

## Important limitation
This is a learning prototype, not a production anti-phishing product. It may miss new scams or flag legitimate messages. Never enter passwords, OTPs, or financial details after following an email link; independently open the official website or app.
