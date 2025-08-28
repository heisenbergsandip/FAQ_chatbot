# src/preprocess.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

class FAQPreprocessor:
    def __init__(self, dataset_path):
        self.df = pd.read_csv(dataset_path)
        # Strip extra whitespace
        self.df['question'] = self.df['question'].str.strip()
        self.df['answer'] = self.df['answer'].str.strip()
        self.vectorizer = TfidfVectorizer()
        self.X = self.vectorizer.fit_transform(self.df['question'])

    def get_data(self):
        return self.df, self.vectorizer, self.X
