# Zero-Shot Sentiment Analyzer

A Python-based sentiment analysis application that uses natural language processing (NLP) and a pretrained DistilBERT model to classify text as positive, negative, or neutral without additional model training.

## Features

- Zero-shot sentiment classification
- Positive, negative, and neutral sentiment detection
- Confidence scores for each sentiment label
- Local inference using Hugging Face Transformers
- Natural Language Inference (NLI)
- Few-shot prompt engineering examples
- Optional Groq LLM integration (currently disabled)
- No API key required for local inference

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Model loading and inference |
| DistilBERT | Pretrained NLP model |
| OpenAI SDK | Optional Groq API integration |
| Python-dotenv | Environment variable management |
| Tiktoken | Tokenization utilities |

## AI Model

**Model:** `typeform/distilbert-base-uncased-mnli`

A lightweight DistilBERT model fine-tuned on the Multi-Genre Natural Language Inference (MNLI) dataset, enabling zero-shot text classification.

## How It Works

1. Accepts text as input.
2. Passes the text to the zero-shot classification pipeline.
3. Evaluates the text against three candidate sentiment labels.
4. Calculates confidence scores for each label.
5. Returns ranked sentiment labels and their scores.

```mermaid
flowchart TD
    A[Input Text] --> B[Sentiment Analyzer]
    B --> C[DistilBERT Model]
    C --> D[Zero-Shot Classification]
    D --> E[Positive]
    D --> F[Negative]
    D --> G[Neutral]
    E --> H[Ranked Confidence Scores]
    F --> H
    G --> H
```

## Installation

### Create a Virtual Environment

```bash
python3 -m venv .venv
```

### Activate the Virtual Environment

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Dependencies

```txt
python-dotenv
openai
tiktoken
torch
transformers
```

## Usage

```python
analyzer = Analyzer()

sentiment = analyzer.sentiment_analysis(
    "The movie is perfect"
)

print(sentiment)
```

### Example Output

```json
{
    "sequence": "The movie is perfect",
    "labels": ["positive", "neutral", "negative"],
    "scores": [0.97, 0.02, 0.01]
}
```

*Confidence scores are illustrative. Actual results may vary.*

## Concepts Explored

- Natural Language Processing (NLP)
- Sentiment Analysis
- Zero-Shot Classification
- Few-Shot Prompt Engineering
- Natural Language Inference (NLI)
- BERT and DistilBERT Architecture
- Hugging Face Pipelines
- Pretrained Model Inference
- Large Language Model API Integration

## Potential Use Cases

- Customer feedback analysis
- Product review classification
- Social media sentiment monitoring
- Customer support ticket analysis
- Survey response analysis

