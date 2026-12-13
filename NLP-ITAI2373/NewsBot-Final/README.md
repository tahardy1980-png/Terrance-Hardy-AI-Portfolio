# NewsBot Intelligence System

**Developer:** Terrance Hardy  
**Program:** Applied AI and Robotics  
**Course:** ITAI 2373 – Natural Language Processing

## Project Overview

NewsBot is a Python-based Natural Language Processing (NLP) application designed to analyze text and produce structured information about sentiment and subject matter.

The project demonstrates text preprocessing, sentiment analysis, rule-based topic detection, and a separate machine learning experiment using Latent Dirichlet Allocation (LDA).

## Features

- Text cleaning and normalization
- Word tokenization
- Stopword removal
- Sentiment analysis using VADER
- Rule-based topic detection
- Unsupervised topic-modeling experiment using LDA
- Command-line execution

## Technologies

- Python 3
- Natural Language Toolkit (NLTK)
- Scikit-learn
- VADER Sentiment Analyzer
- Git and GitHub

## Project Structure

| File | Purpose |
|---|---|
| `newsbot.py` | Main application integrating preprocessing, sentiment analysis, and keyword-based topic detection |
| `preprocess.py` | Text cleaning, tokenization, and stopword removal |
| `sentiment.py` | Standalone sentiment-analysis module |
| `topic_model.py` | Separate LDA topic-modeling experiment |
| `requirements.txt` | Required Python packages |

## Installation

Python 3 is required.

Install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

NLTK resources are downloaded automatically when the relevant scripts execute. An internet connection may be required on the first run.

## Running NewsBot

Execute the main application:

```bash
python3 newsbot.py
```

Run the separate topic-modeling experiment:

```bash
python3 topic_model.py
```

## Results and Evaluation

### Main NewsBot Application

**Test input:**

AI and machine learning are transforming technology and data science.

**Observed output:**

```text
--- NEWSBOT ANALYSIS ---
Clean Text: ['ai', 'machine', 'learning', 'transforming', 'technology', 'data', 'science']
Sentiment: Neutral
Topic: Technology / AI
Scores: {'neg': 0.0, 'neu': 1.0, 'pos': 0.0, 'compound': 0.0}
```

The application successfully processed the sample text, calculated sentiment scores, and assigned a topic using predefined keywords.

### Machine Learning Experiment

The separate LDA model analyzed five sample documents and produced two topics.

**Observed results:**

```text
Topic 1 : ['season', 'debates', 'heating', 'political', 'election']
Topic 2 : ['teams', 'championship', 'learning', 'ai', 'machine']
```

The results demonstrate unsupervised topic discovery using a document-term matrix.

## Limitations

- The main application uses predefined keywords rather than a trained topic classifier.
- The LDA experiment is separate from the main NewsBot pipeline.
- The LDA dataset contains only five sample documents.
- The experiment requests two topics even though the documents cover three general subject areas.
- The system has not been evaluated against a large labeled news dataset.
- The current implementation is a command-line demonstration rather than a deployed application.

## Learning Outcomes

Through this project, I practiced:

1. Building a modular Python application.
2. Cleaning and tokenizing unstructured text.
3. Applying VADER sentiment analysis.
4. Implementing rule-based topic detection.
5. Experimenting with unsupervised machine learning using LDA.
6. Interpreting model output and recognizing limitations.
7. Using Git and GitHub to organize and document source code.

## Future Improvements

- Integrate the LDA experiment into the main application.
- Expand the dataset using real news articles.
- Evaluate topic classification against labeled examples.
- Improve text preprocessing.
- Develop a user interface for interactive text analysis.