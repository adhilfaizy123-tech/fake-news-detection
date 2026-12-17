# Fake News Detection Using Machine Learning

## Project Description

This project uses machine learning and Natural Language Processing (NLP) to classify news articles as **FAKE** or **REAL**. It is implemented in Python using a Jupyter Notebook.

The dataset contains 6,335 news records with four columns: an index column (`Unnamed: 0`), the news title (`title`), the article content (`text`), and its classification (`label`). The article text is converted into numerical word-count features using Scikit-learn's `CountVectorizer`. A **Multinomial Naive Bayes** classifier is then trained to identify patterns associated with fake and real news.

The data is divided into training and testing sets, with 75% used for training and 25% for testing. A Scikit-learn `Pipeline` combines text vectorization and model training. The model is evaluated using accuracy, a confusion matrix, and a classification report.

On the notebook's test split, the model achieved approximately **89.27% accuracy**. This is an experimental result on the supplied dataset; it does not guarantee that predictions about new articles are correct. The model should be treated as a learning project rather than a reliable fact-checking system.

## Features

- Loads and explores a labelled news dataset.
- Converts article text into word-count features.
- Trains a Multinomial Naive Bayes classifier.
- Predicts whether news articles are FAKE or REAL.
- Evaluates performance using accuracy, precision, recall, F1-score, and a confusion matrix.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- CountVectorizer
- Multinomial Naive Bayes
- Jupyter Notebook

## Dataset

Place `news.csv` in your working directory. The notebook currently uses a Google Drive file path; update the `pd.read_csv(...)` path in the notebook to match the location of your dataset.

The CSV file must contain the columns `text` and `label`. The notebook also uses `title` and `Unnamed: 0` when exploring the data.

## Installation

Install the required packages:

```bash
pip install pandas scikit-learn jupyter
```

## How to Run

1. Download or place `news.csv` in your project folder.
2. Open `fake_news_byAbu.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
3. Update the dataset path in the CSV loading cell.
4. Run the notebook cells in order to train and evaluate the model.
5. Use the prediction section as an example of classifying a news article.

## Evaluation

- **Training records:** 4,751
- **Testing records:** 1,584
- **Accuracy:** 89.27%

## Disclaimer

Predictions are based on patterns learned from the training dataset. They may be incorrect, especially for recent events, unfamiliar topics, or misleading articles. Always verify news using reliable sources.
