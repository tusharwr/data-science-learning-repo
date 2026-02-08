# NLP

Text classification, sentiment, simple NER (basic → advanced).

## Public datasets

- **IMDB Sentiment**: [ai.stanford.edu/~amaas/data/sentiment](https://ai.stanford.edu/~amaas/data/sentiment/) — or via `tf.keras.datasets.imdb`
- **AG News**: [huggingface.co/datasets/ag_news](https://huggingface.co/datasets/ag_news) — news classification
- **Spam**: UCI Spam — [archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)

## Projects

| Level | Notebook | Description |
|-------|----------|-------------|
| Basic | [01_text_classification_bow.ipynb](01_text_classification_bow.ipynb) | Bag-of-words + classifier on small corpus |
| Intermediate | [02_sentiment_analysis.ipynb](02_sentiment_analysis.ipynb) | Sentiment with TF-IDF or simple embeddings |
| Advanced | [03_ner_basics.ipynb](03_ner_basics.ipynb) | Simple NER with regex or small model intro |
