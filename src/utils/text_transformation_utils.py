import re
from functools import lru_cache

import ftfy
import emoji
from nltk.corpus import stopwords

word_regex = r'[\s.?!,]+'
sentence_regex = '[.?!]'


@lru_cache(maxsize=None)
def _english_stopwords() -> frozenset[str]:
    try:
        return frozenset(stopwords.words('english'))
    except LookupError as error:
        raise LookupError("The NLTK stopwords corpus is missing, download it once with: "
                          "python -m nltk.downloader stopwords") from error


def _words(text: str) -> list[str]:
    return [word for word in re.split(word_regex, text) if word]


def _count_sentences(text: str) -> int:
    return sum(1 for sentence in re.split(sentence_regex, text) if _words(sentence))


def clean_text(text: str) -> str:
    """
    Cleanses the provided text corpus from various impurities.
    Also removes isolated letters (Articles, Conjunctions, Prepositions, and other meaningless wastes of characters).
    :param text:
    :return:
    """

    # replaces emoji with their textual code (:thumbs_up:)
    text = emoji.demojize(text, delimiters=(" ", " "))
    # fix mojibake (encoding mix-ups), by detecting patterns of UTF-8 characters that was decoded wrong
    text = ftfy.fix_text(text)

    # standardize text to lowercase
    text = text.lower()

    # clear html and xml tags
    html = re.compile(r'<[^>]+>')
    text = html.sub(r'', text)
    # remove urls
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # remove username handles
    text = re.sub("@\\w+", '', text)

    # remove isolated letters
    text = re.sub(r'(?<=\s)[a-z](?=\s)', '', text)

    # drop english stopwords and collapse whitespace
    english_stopwords = _english_stopwords()
    return " ".join(word for word in text.split() if word not in english_stopwords)


def calculate_ari_score(text: str) -> float:
    """
    Calculates the Automated Readability Index, a readability test designed to gauge the understandability of a text.
    It considers the number of characters per word and the number of words per sentence to estimate the text complexity.
    :param text:
    :return: The score, 0.0 for a text without words.
    """
    words = len(_words(text))
    if not words:
        return 0.0
    return 4.71 * (len(text) / words) + 0.5 * (words / _count_sentences(text)) - 21.43


def calculate_eflaw_score(text: str) -> float:
    """
    Calculates the McAlpine EFLAW readability score: (words + mini-words) / sentences,
    where mini-words have at most 3 characters.
    :param text:
    :return: The score, 0.0 for a text without words.
    """
    words = _words(text)
    if not words:
        return 0.0
    mini_words = sum(1 for word in words if len(word) <= 3)
    return (len(words) + mini_words) / _count_sentences(text)


def calculate_clri_score(text: str) -> float:
    """
    Calculates the Coleman-Liau Readability Index, a readability test specific for educational contexts.
    It uses characters per word and sentences per word to determine the readability level.
    :param text:
    :return: The score, 0.0 for a text without words.
    """
    words = len(_words(text))
    if not words:
        return 0.0
    letters_per_100_words = 100 * len(text) / words
    sentences_per_100_words = 100 * _count_sentences(text) / words
    return 0.0588 * letters_per_100_words - 0.296 * sentences_per_100_words - 15.8
