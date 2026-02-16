# Supplier Entity Resolution System

## Overview
This project implements an intelligent **Entity Resolution (ER)** system designed to clean, deduplicate, and match "dirty" supplier data (leads) against a clean master database. 

The system handles common data quality issues such as:
*   Typos and misspellings (e.g., "Gogle" vs "Google").
*   Cross-language matching (Hebrew/English transliteration).
*   Partial or missing information (missing phone numbers).
*   Semantic variations (e.g., "IAI" vs "Israel Aerospace Industries").

## 🚀 Approaches Implemented

The project compares two distinct approaches:

### 1. The Classical Hybrid Pipeline (Fast & Scalable)
A deterministic and probabilistic funnel:
1.  **Normalization:** Cleaning text and normalizing phone numbers.
2.  **Blocking:** Using TF-IDF/Phonetic indexing to retrieve top candidates (reducing $O(N^2)$ complexity).
3.  **Scoring:** A hybrid score combining Levenshtein Distance (text) and Cosine Similarity (semantics).

### 2. The LLM Reasoning Agent (High Precision)
A **ReAct (Reason + Act)** based agent using OpenAI's GPT models.
*   The agent analyzes the raw input record.
*   It "decides" which search tool to use (search by name, search by phone).
*   It evaluates the candidates returned by the database.
*   It outputs a final decision with a logical explanation (Reasoning).

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/supplier-resolution.git
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up environment variables (for the LLM Agent):
   Create a `.env` file and add:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```

## 💻 Usage

### Running the Pipeline
To run the standard cleaning and matching process:
```bash
python main.py --mode pipeline
```

### Running the Agent
To run the LLM-based resolution on difficult cases:
```bash
python main.py --mode agent
```

## 📊 Logic Flow

1. **Preprocessing:** 
   - Hebrew text is transliterated to English (e.g., "בנק הפועלים" -> "Bank Hapoalim").
   - Phone numbers are stripped to digits.
   
2. **Candidate Generation:** 
   - We use `TfidfVectorizer` (character n-grams) to find potential matches even with heavy typos.

3. **Decision Making:**
   - **Auto Match:** Score > 85
   - **Human Review:** 60 < Score < 85
   - **New Supplier:** Score < 60

## 📂 Project Structure
- `src/cleaner.py`: Text normalization utilities.
- `src/matcher.py`: Fuzzy logic and Vectorization.
- `src/agent.py`: The LLM Agent implementation.
