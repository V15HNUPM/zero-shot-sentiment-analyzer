from dotenv import load_dotenv
import os
from openai import OpenAI
from transformers import pipeline

load_dotenv()


class Analyzer:
    def __init__(self):
        # self.llm = OpenAI(
        #     api_key=os.getenv('GROQ_API_KEY'),
        #     base_url='https://api.groq.com/openai/v1'
        # )
        self.classifier = pipeline(
            'zero-shot-classification', model="typeform/distilbert-base-uncased-mnli")
        self.messages = [{
            'role': 'system',
            'content': 'Classify the sentiment of the text as positive,negative,or neutral.'
        },
            {
            'role': 'system',
            'content': 'Classify the sentiment as Positive, Negative, or Neutral. Return only the sentiment label.'
        },
            {
            'role': 'user',
            'content': 'I love this movie.'
        },
            {
            'role': 'assistant',
            'content': 'Positive'
        },
            {
            'role': 'user',
            'content': 'The food is terrible.'
        },
            {
            'role': 'assistant',
            'content': 'Negative'
        },
            {
            'role': 'user',
            'content': 'The sky is blue.'
        },
            {
            'role': 'assistant',
            'content': 'Neutral'
        }
        ]

    def sentiment_analysis(self, text):
        # response = self.llm.chat.completions.create(
        #     model='openai/gpt-oss-20b',
        #     temperature=0.1,
        #     messages=[
        #         *self.messages,
        #         {
        #             'role': 'user',
        #             'content': text
        #         }
        #     ],
        # )
        labels = ['positive', 'negative', 'neutral']
        result = self.classifier(text, candidate_labels=labels)
        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis('the movie is perfect')
    print(sentiment)


if __name__ == '__main__':
    main()
