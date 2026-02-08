# Data Science & ML Learning Projects

![CI](https://github.com/tusharwr/data-science-learning-repo/actions/workflows/ci.yml/badge.svg)

This repository is a curated collection of focused, learn-by-doing projects across ML, deep learning, NLP, and GenAI. Each topic contains small, incremental projects from Basic to Advanced using public datasets suitable for learning and coding competitions.

**Goal:** Keep things simple and educational. Each project demonstrates a concept, a short notebook, and a small runnable example.

## Showcase (Highlighted Projects)

- `agentic/` — LLM agents and tool integration (prompting, orchestration)
- `genai/` — embeddings, RAG, prompt engineering
- `machine_learning/` — classic ML: Titanic, Iris, house prices (pipelines + evaluation)
- `deep_learning/` — CNNs, transfer learning examples
- `nlp/` — text classification and NER
- `model_monitoring/` — drift detection and simple monitoring patterns
- `timeseries/` — (new) basic to intermediate time-series forecasting examples

## Project Structure

| Folder | Topics | Level |
|--------|--------|--------|
| agentic/ | LLM agents, tools, simple workflows | Basic to Advanced |
| genai/ | Prompting, RAG basics, embeddings | Basic to Advanced |
| machine_learning/ | Classification, regression, pipelines | Basic to Advanced |
| deep_learning/ | CNNs, RNNs, transfer learning | Basic to Advanced |
| feature_engineering/ | Encoding, scaling, selection | Basic to Advanced |
| clustering/ | K-Means, hierarchical, DBSCAN | Basic to Advanced |
| nlp/ | Text classification, NER, sentiment | Basic to Advanced |
| model_monitoring/ | Drift, metrics, simple dashboards | Basic to Advanced |
| timeseries/ | Forecasting, time-series analysis | Basic to Advanced |

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m pip install -r timeseries/requirements.txt  # optional
```

## Running Examples

**Notebooks:** Open with Jupyter or VS Code. Each folder has a `01_*.ipynb` to start.

**Scripts:** Small demo runners (e.g., `python machine_learning/iris_example.py`)

```bash
python agentic/simple_agent.py
python machine_learning/iris_example.py
python timeseries/example.py
python clustering/kmeans_example.py
python nlp/sentiment_example.py
```

## Tests

Run the test suite:

```bash
pytest -q
```

## Docker Setup

Run the entire project in Docker with Jupyter Lab pre-configured:

```bash
docker-compose up
```

Then open your browser to `http://localhost:8888` — all notebooks and scripts are accessible in the container.

**Without Docker Compose:**

```bash
docker build -t data-science-lab .
docker run -p 8888:8888 -v $(pwd):/workspace data-science-lab
```

## Resume Alignment

See [PROJECTS.md](PROJECTS.md) for curated project descriptions and which resume bullets each project supports.

## Author

Tushar Singh · [LinkedIn](https://linkedin.com/in/tushars27)

**License:** MIT
