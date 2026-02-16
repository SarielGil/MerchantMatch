# 🎯 Merchant Match — Entity Resolution System

> Match messy, real-world merchant records to a clean master database using a 3-tier approach: classical fuzzy matching, LLM reasoning, and an autonomous ReAct agent.

---

## 🚀 Recent Highlights: Israeli Entity Resolution
We recently stress-tested the system using a dataset of **720,000+ Israeli Companies**.
- **Categorized Testing**: Evaluation across In-Distribution, Messy/Corrupted, and Out-of-Distribution (Made-up) records.
- **Agent Intelligence**: The Advanced Agent correctly identifies fictional entities (like "Space Falafel Ltd") as NEW entities, while baseline fuzzy matching incorrectly forces matches.
- **Thinking Logs**: The Advanced Agent now exposes its "Mental Model" — you can see it decide to search by name, cross-reference by address, and then weigh the evidence before deciding.

---

## 🛠 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT: Dirty Record                      │
│              { raw_name: "Hull House Assn.", phone: "312-..." } │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│              STEP 1: Text Normalization (cleaner.py)            │
│  • Hebrew → English transliteration                             │
│  • Phone normalization (strip country codes, leading zeros)     │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│            TIER 1: Baseline Matcher (matcher.py)                │
│  • TF-IDF vectorization (char n-grams, 2-4)                    │
│  • Fast cosine similarity lookup                                │
│  • Cost: $0 | Speed: <5ms                                       │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│            TIER 2: Regular Agent (agent.py)                     │
│  • Fixed RAG: Sends top candidates to GPT-4o-mini               │
│  • Cost: ~$0.002 | Speed: ~1.5s                                 │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│          TIER 3: Advanced Agent (agent_advanced.py)             │
│  • Gemini 1.5 Flash with ReAct Thinking Process                 │
│  • Tools: search_by_name(), search_by_phone(), search_by_adr()  │
│  • Smartly handles NEW vs MATCH vs UNCERTAIN                    │
│  • Cost: ~$0.005 | Speed: ~2-4s                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

- `src/`: Core logic (cleaner, matcher, agents, deduplicator).
- `notebooks/`: 
  - `comprehensive_comparison.ipynb`: Detailed performance analysis.
  - `israeli_experiment_categorized.ipynb`: Stress-testing with Israeli company data.
- `data/`: Master records and messy test sets (Israeli companies, Chicago Dedupe dataset).
- `error_analysis.py`: Tool to isolate and categorize agent mistakes for improvement.

---

## 🚦 Installation & Setup

1. **Clone & Virtual Env**:
   ```bash
   git clone <repo-url>
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **API Configuration**:
   Create a `.env` file based on `.env.example`:
   ```bash
   OPENAI_API_KEY=sk-...
   GOOGLE_API_KEY=AIza...
   ```

3. **Run Experiments**:
   ```bash
   # Run the Israeli Companies benchmark
   python3 run_israeli_experiment.py
   ```

---

## ✅ Current Status
- [x] **Hebrew Support**: Transliteration and normalization for Israeli entity resolution.
- [x] **Agentic Reasoning**: Advanced Agent uses function calling and multi-step investigation.
- [x] **Early Stopping**: Efficiency boost — agents skip compute for 100% exact name matches.
- [x] **Error Analysis**: Built-in script to capture and analyze agent failures.
- [x] **Quota Management**: Optimized for Gemini free-tier stability.

---

## 🗺 Roadmap
- [ ] **Address Geocoding**: Convert address strings to lat/long for high-precision spatial matching.
- [ ] **Graph Deduplication**: Link entities together in a graph to resolve complex corporate structures.
- [ ] **Active Learning**: Use agent mistakes to generate new training examples for fine-tuning.

---

## 📄 License
Educational Research Project.
