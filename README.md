
# Cloud-Based Intrusion Detection System

A machine learning-based intrusion detection system that analyzes network traffic and identifies normal and potentially malicious activities using a Random Forest classifier.

## Features

- Network traffic classification
- Random Forest machine learning model
- NSL-KDD dataset support
- Single traffic prediction
- Batch CSV/TXT file analysis
- Detection category breakdown
- Dashboard with model evaluation metrics
- Input validation and error handling

## Technologies Used

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- Joblib
- HTML, CSS and JavaScript

## Project Structure

cloud_ids/
├── app.py
├── preprocess.py
├── train.py
├── requirements.txt
├── .gitignore
├── README.md
├── artifacts/
├── data/
└── templates/

## Installation

1. Clone the repository:

   git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project directory:

   cd cloud_ids

3. Create a virtual environment:

   python -m venv venv

4. Activate the environment:

   Windows:
   venv\Scripts\activate

5. Install dependencies:

   pip install -r requirements.txt

## Run the Application

python app.py

Open in your browser:

http://127.0.0.1:5000

## Model

The system uses a Random Forest classifier trained on the NSL-KDD dataset to classify network traffic into normal and attack categories.

## Disclaimer

This project is developed for educational and academic purposes.
