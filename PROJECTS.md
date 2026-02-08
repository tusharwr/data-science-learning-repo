# Projects Index

This document maps repository folders to concise project descriptions, learning goals, key files, and public dataset links. Use this to highlight projects on your resume or in interviews.

- agentic/
  - Focus: LLM agents, tool integration, simple orchestrations
  - Level: Basic → Advanced
  - Key files: `agentic/01_simple_agent.ipynb`, `agentic/02_agent_with_tools.ipynb`
  - Datasets / sources: Hugging Face datasets, example transcripts in `agentic-intent-rootcause/data/sample_transcripts.json`
  - Resume bullets: "Built LLM agent prototypes for intent and root-cause analysis using prompt engineering and tool integrations."

- genai/
  - Focus: Prompt engineering, embeddings, RAG basics
  - Level: Basic → Advanced
  - Key files: `genai/01_prompting_basics.ipynb`, `genai/02_embeddings_and_similarity.ipynb`
  - Resume bullets: "Implemented embeddings and simple retrieval-augmented-generation demos."

- machine_learning/
  - Focus: Classic ML pipelines (Titanic, Iris, House Prices)
  - Level: Basic → Advanced
  - Key files: `machine_learning/01_iris_classification.ipynb`, `machine_learning/02_titanic_pipeline.ipynb`
  - Datasets: Kaggle Titanic, UCI Iris
  - Resume bullets: "Built end-to-end ML pipelines including preprocessing, model selection, and evaluation."

- deep_learning/
  - Focus: MLPs, CNNs, transfer learning
  - Level: Basic → Advanced
  - Key files: `deep_learning/01_mnist_mlp.ipynb`, `deep_learning/03_transfer_learning.ipynb`
  - Resume bullets: "Developed CNN and transfer-learning experiments on vision datasets."

- nlp/
  - Focus: Text classification, sentiment analysis, NER
  - Level: Basic → Advanced
  - Key files: `nlp/01_text_classification_bow.ipynb`, `nlp/03_ner_basics.ipynb`
  - Resume bullets: "Implemented classic NLP pipelines and named-entity recognition examples."

- model_monitoring/
  - Focus: Data drift, metrics, simple alerting patterns
  - Level: Basic → Advanced
  - Key files: `model_monitoring/01_metrics_and_thresholds.ipynb`, `model_monitoring/02_data_drift_psi.ipynb`
  - Resume bullets: "Built simple monitoring and drift detection experiments for ML models."

- timeseries/  (NEW)
  - Focus: Time-series forecasting fundamentals (visualization, baseline forecasting, simple models)
  - Level: Basic → Intermediate
  - Key files: `timeseries/01_time_series_forecasting.ipynb`, `timeseries/example.py`
  - Public dataset: Airline passengers CSV — https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv
  - Resume bullets: "Explored time-series forecasting techniques and evaluation on public datasets."

Notes
- Keep notebooks short and focused (one concept per notebook).
- Add a short `example.py` runner where feasible so recruiters can quickly run a script without opening the notebook.
- Use public dataset links in notebook headers for reproducibility.

If you want, I can also generate short README badges and a minimal GitHub Actions CI workflow next.