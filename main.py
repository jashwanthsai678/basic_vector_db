
import faiss                  # Vector database for similarity search
import numpy as np            # Numerical operations
from sklearn.feature_extraction.text import TfidfVectorizer  # To convert text to vectors


documents = [
    "Artificial intelligence and machine learning are transforming technology.",
    "Deep learning is a subset of machine learning.",
    "Vector databases are used for similarity search and recommendation systems.",
    "Python is a versatile programming language for AI development.",
    "Quantum computing is the future of fast computations."
]


vectorizer = TfidfVectorizer()          # Create a TF-IDF vectorizer
vectors = vectorizer.fit_transform(documents).toarray().astype('float32')  
# Fit on documents and convert to dense float32 array

dim = vectors.shape[1]  # Get vector dimension (needed for FAISS)


index = faiss.IndexFlatL2(dim)  # L2 = Euclidean distance index
index.add(vectors)              # Add document vectors to the index


query = ["machine learning applications"]   # A search query
query_vec = vectorizer.transform(query).toarray().astype('float32')  
# Convert query to vector

k = 3  # Number of results to retrieve
distances, indices = index.search(query_vec, k)  
# Search for the top k nearest neighbors


print("Query:", query[0])
for rank, idx in enumerate(indices[0]):
    print(f"{rank+1}. {documents[idx]} (Distance: {distances[0][rank]:.4f})")
