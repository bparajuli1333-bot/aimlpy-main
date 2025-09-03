try:
    from transformers import pipeline
    sentiment_pipeline = pipeline("sentiment-analysis")
except ImportError:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()

    def _vader_pipeline(text: str):
        scores = analyzer.polarity_scores(text)
        if scores["compound"] >= 0.05:
            return [{"label": "POSITIVE", "score": scores["compound"]}]
        elif scores["compound"] <= -0.05:
            return [{"label": "NEGATIVE", "score": abs(scores["compound"])}]
        else:
            return [{"label": "NEUTRAL", "score": 0.5}]

    sentiment_pipeline = _vader_pipeline
