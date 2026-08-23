# text_generator.py
# Day 7 NLP Project 2
# Bigram and Trigram Language Models with Perplexity and Text Generation

import math
import random
from collections import Counter, defaultdict


def build_ngram_model(corpus, n):
    """Build a count-based n-gram model."""
    model = defaultdict(Counter)

    for sentence in corpus:
        tokens = ["<s>"] * (n - 1) + sentence + ["</s>"]

        for i in range(len(tokens) - n + 1):
            context = tuple(tokens[i:i + n - 1])
            next_word = tokens[i + n - 1]
            model[context][next_word] += 1

    return model


def probability(model, context, word, vocab_size, alpha=1.0):
    """Laplace-smoothed P(word | context)."""
    context = tuple(context)
    total = sum(model[context].values()) + alpha * vocab_size
    count = model[context].get(word, 0) + alpha
    return count / total


def perplexity(model, test_corpus, n, vocab_size, alpha=1.0):
    """Calculate perplexity. Lower is better."""
    log_prob = 0.0
    total_words = 0

    for sentence in test_corpus:
        tokens = ["<s>"] * (n - 1) + sentence + ["</s>"]

        for i in range(n - 1, len(tokens)):
            context = tuple(tokens[i - (n - 1):i])
            word = tokens[i]

            p = probability(model, context, word, vocab_size, alpha)
            log_prob += math.log(p)
            total_words += 1

    return math.exp(-log_prob / total_words)


def generate_text(model, n, max_words=30):
    """Generate text by sampling from observed n-gram counts."""
    context = ["<s>"] * (n - 1)
    result = []

    for _ in range(max_words):
        ctx = tuple(context[-(n - 1):])

        if ctx not in model:
            break

        words = list(model[ctx].keys())
        weights = list(model[ctx].values())

        next_word = random.choices(words, weights=weights, k=1)[0]

        if next_word == "</s>":
            break

        result.append(next_word)
        context.append(next_word)

    return " ".join(result)


def prepare_corpus(text):
    """Simple sentence/token preprocessing."""
    sentences = []
    for sentence in text.lower().replace("!", ".").replace("?", ".").split("."):
        tokens = [word.strip(" ,;:'\"()[]") for word in sentence.split()]
        tokens = [word for word in tokens if word]
        if tokens:
            sentences.append(tokens)
    return sentences


# Replace this with a larger real corpus if available.
corpus_text = """
the sun rose over the quiet town.
the people walked through the town.
the dog ran through the park.
the cat sat near the old tree.
the children played in the park.
the sun set behind the mountain.
the people returned home at night.
the dog barked at the cat.
the cat watched the moon.
the town became quiet at night.
"""

corpus = prepare_corpus(corpus_text)

# Hold out 25% of the corpus for testing
split_index = int(len(corpus) * 0.75)
train_corpus = corpus[:split_index]
test_corpus = corpus[split_index:]

# Vocabulary includes training words plus end token for smoothing.
vocabulary = set(word for sentence in train_corpus for word in sentence)
vocabulary.add("</s>")
vocab_size = len(vocabulary)

bigram_model = build_ngram_model(train_corpus, n=2)
trigram_model = build_ngram_model(train_corpus, n=3)

print("Vocabulary size:", vocab_size)

print("\nGenerated Bigram Text:")
for _ in range(3):
    print("-", generate_text(bigram_model, n=2))

print("\nGenerated Trigram Text:")
for _ in range(3):
    print("-", generate_text(trigram_model, n=3))

bigram_pp = perplexity(
    bigram_model, test_corpus, n=2, vocab_size=vocab_size, alpha=1.0
)
trigram_pp = perplexity(
    trigram_model, test_corpus, n=3, vocab_size=vocab_size, alpha=1.0
)

print("\nModel Quality on Held-Out Test Set")
print(f"Bigram perplexity : {bigram_pp:.4f}")
print(f"Trigram perplexity: {trigram_pp:.4f}")

if bigram_pp < trigram_pp:
    print("Bigram performed better on this small corpus.")
else:
    print("Trigram performed better on this small corpus.")