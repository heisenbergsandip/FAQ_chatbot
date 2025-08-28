
---
# 📢 Public Grievances FAQ Chatbot

This is a **hybrid chatbot** built with Python and Streamlit that helps users get answers to **public grievances FAQ**. It supports **semantic search** for FAQs, **fuzzy matching for greetings**, and stores chat history for a better user experience.

---

## 🛠 Features

- **FAQ Semantic Search:** Finds the closest FAQ question using sentence embeddings.
- **Greeting Recognition:** Responds to greetings (hello, hi, good morning, etc.) even with typos.
- **Hybrid Chatbot:** Combines greetings + FAQ answers.
- **Interactive Chat UI:** Built with Streamlit.
- **Persistent Chat History:** Displays previous messages in order.

---

## 📂 Project Structure

```bash

faq_chatbot/
├── data/
│ └── faq_dataset.csv # CSV containing FAQ questions and answers
├── src/
│ ├── init.py
│ ├── preprocess.py # Preprocess dataset & TF-IDF (optional)
│ ├── retriever.py # TF-IDF based retriever (optional)
│ ├── chatbot.py # Semantic + hybrid chatbot code
│ └── app.py # Streamlit application
├── requirements.txt # Python dependencies
└── README.md # Project documentation

````

---

## ⚡ Installation

1. Clone the repository:

```bash
git remote add origin https://github.com/heisenbergsandip/FAQ_chatbot.git
cd faq_chatbot
````

2. Create and activate a Python virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / Mac
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

> Make sure to have Python 3.10+ installed.

---

## 📝 How to Run

1. Start the Streamlit app:

```bash
streamlit run src/app.py
python -m streamlit run src/app.py
```

2. Open your browser and go to:

```
http://localhost:8501
```

3. Ask questions such as:

* "What are the contact details of DARPG?"
* "How to lodge a grievance?"
* "Good morning"
* "Hello"

---

## 🧩 Customization

* **FAQ Dataset:** Update `data/faq_dataset.csv` with your own FAQ questions and answers.
* **Similarity Threshold:** Change `threshold` in `HybridChatbot` in `chatbot.py` to make semantic matching more or less strict.
* **Greetings:** Add/remove entries in `GREETING_KEYS` and `GREETING_RESPONSES` in `chatbot.py`.

---

## 📦 Requirements

```text
numpy
pandas
scikit-learn
torch
torchvision
torchaudio
sentence-transformers
streamlit
fuzzywuzzy[speedup]
```

---

## ⚡ How it Works

1. **Greeting Detection:** Checks if user input matches any greeting using fuzzy matching or embeddings.
2. **Semantic FAQ Matching:** Encodes all FAQ questions using `SentenceTransformer` and finds the closest match to the user's query.
3. **Hybrid Response:** Returns a greeting reply if applicable, else returns the FAQ answer. If nothing matches, shows a fallback message.

---

## 🖼 Screenshots

![Chatbot UI](./screenshots/chatbot_ui.png)

---

## 📌 License

This project is open source under the MIT License.
