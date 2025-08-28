from sklearn.metrics.pairwise import cosine_similarity

class FAQRetriever:
    def __init__(self, df, vectorizer, X):
        self.df = df
        self.vectorizer = vectorizer
        self.X = X

    def get_answer(self, user_query):
        user_vec = self.vectorizer.transform([user_query])
        similarity = cosine_similarity(user_vec, self.X)
        idx = similarity.argmax()
        return self.df['answer'][idx]
