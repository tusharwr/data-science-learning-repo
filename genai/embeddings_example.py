from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

SAMPLES = [
    "How to train a neural network",
    "Best practices for prompt engineering",
    "Introduction to embeddings and similarity",
]


def compute_similarities(query, docs=SAMPLES):
    vect = TfidfVectorizer().fit_transform([query] + docs)
    cosine_sim = linear_kernel(vect[0:1], vect[1:]).flatten()
    results = sorted(list(enumerate(cosine_sim)), key=lambda x: -x[1])
    return [(docs[i], float(score)) for i, score in results]


if __name__ == '__main__':
    q = 'embeddings for retrieval'
    res = compute_similarities(q)
    print('Query:', q)
    for doc, score in res:
        print(f'{score:.3f}', doc)
