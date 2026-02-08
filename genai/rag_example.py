from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


def run_rag_demo():
    """Minimal RAG demo: embed documents and search for similar passages."""
    documents = [
        "Machine learning is a subset of AI focused on learning from data",
        "Deep learning uses neural networks with multiple layers",
        "Natural language processing handles text and language tasks",
    ]
    query = "What is machine learning?"
    
    vect = TfidfVectorizer()
    doc_vectors = vect.fit_transform(documents)
    query_vector = vect.transform([query])
    
    similarities = cosine_similarity(query_vector, doc_vectors).flatten()
    best_idx = np.argmax(similarities)
    return documents[best_idx], float(similarities[best_idx])


if __name__ == '__main__':
    doc, score = run_rag_demo()
    print(f'Most relevant doc: "{doc}"')
    print(f'Similarity score: {score:.3f}')
