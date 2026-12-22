
from sklearn.feature_extraction.text import TfidfVectorizer

documents = ["government announces new policy",
    "government announces tax policy",
    "celebrity announces new movie"
]

print("Documents:", documents)

tfidf_vector = TfidfVectorizer()

x = tfidf_vector.fit_transform(documents)

print("\nVocabulary:")
print(tfidf_vector.get_feature_names_out())
print("\nTF-IDF Matrix:")
print(x.toarray())

print("\nMatrix Shape:")
print(x.shape)