# src/chatbot.py
import torch
from sentence_transformers import SentenceTransformer, util
from fuzzywuzzy import fuzz

# ------------------ Greetings Setup ------------------
GREETING_KEYS = [
    "hello", "hi", "hey", "good morning", "good afternoon",
    "good evening", "how are you", "gm", "hey there","byee"
]

GREETING_RESPONSES = [
    "Hello! How can I help you with public grievances today?",
    "Hi there! Feel free to ask any question about public grievances.",
    "Hey! I'm here to help you with your questions.",
    "Good morning! How can I assist you today?",
    "Good afternoon! How can I assist you today?",
    "Good evening! How can I assist you today?",
    "I'm just a bot, but I'm ready to help you with your queries!",
    "Good morning! How can I assist you today?",
    "Hey! How can I assist you today?",
    "Goodbye! Have a great day!"
]

# Load a small embedding model for greetings (optional, can reuse main model)
greeting_model = SentenceTransformer('all-MiniLM-L6-v2')
greeting_embeddings = greeting_model.encode(GREETING_KEYS, convert_to_tensor=True)

def handle_greetings(user_input):
    user_input_lower = user_input.lower().strip()

    # 1️⃣ Fuzzy match first
    for key, response in zip(GREETING_KEYS, GREETING_RESPONSES):
        if fuzz.ratio(user_input_lower, key) > 70:  # 70% similarity
            return response

    # 2️⃣ Semantic embeddings fallback
    query_embedding = greeting_model.encode(user_input_lower, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, greeting_embeddings)
    best_score, best_idx = scores.max(dim=1)
    if best_score.item() > 0.5:  # similarity threshold
        return GREETING_RESPONSES[best_idx.item()]

    return None

# ------------------ Semantic FAQ Chatbot ------------------
class SemanticChatbot:
    def __init__(self, df):
        self.df = df
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = self.model.encode(df['question'], convert_to_tensor=True)

    def get_answer(self, user_query):
        query_embedding = self.model.encode(user_query, convert_to_tensor=True)
        scores = util.cos_sim(query_embedding, self.embeddings)
        best_score, best_idx = scores.max(dim=1)
        return best_score.item(), best_idx.item()

# ------------------ Hybrid Chatbot (Greetings + FAQ) ------------------
class HybridChatbot(SemanticChatbot):
    def __init__(self, df, threshold=0.4):
        super().__init__(df)
        self.threshold = threshold  # similarity threshold for FAQ

    def generate_response(self, user_input):
        # Step 1: Check for greetings
        greeting_reply = handle_greetings(user_input)
        if greeting_reply:
            return greeting_reply

        # Step 2: Check FAQ similarity
        score, idx = self.get_answer(user_input)
        if score < self.threshold:
            return "Sorry, I don’t have an answer to that. Please ask something from the public grievances FAQ."

        return self.df['answer'][idx]
