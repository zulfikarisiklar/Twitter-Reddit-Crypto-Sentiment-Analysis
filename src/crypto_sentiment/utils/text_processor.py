"""Text preprocessing utilities for sentiment analysis."""

import re
import string
from typing import List, Optional
import unicodedata


class TextProcessor:
    """Text preprocessing utilities for social media content."""

    # Common crypto-related terms and their variations
    CRYPTO_ALIASES = {
        "bitcoin": ["btc", "bitcoin", "₿"],
        "ethereum": ["eth", "ethereum", "ether"],
        "solana": ["sol", "solana"],
        "cardano": ["ada", "cardano"],
        "dogecoin": ["doge", "dogecoin"],
        "ripple": ["xrp", "ripple"],
        "polkadot": ["dot", "polkadot"],
        "litecoin": ["ltc", "litecoin"],
        "chainlink": ["link", "chainlink"],
        "polygon": ["matic", "polygon"],
        "avalanche": ["avax", "avalanche"],
        "shiba": ["shib", "shiba", "shiba inu"],
        "binance": ["bnb", "binance"],
        "tether": ["usdt", "tether"],
        "usd coin": ["usdc", "usd coin"],
    }

    # Sentiment-related crypto slang
    CRYPTO_SLANG = {
        "hodl": "hold",
        "fomo": "fear of missing out",
        "fud": "fear uncertainty doubt",
        "mooning": "rising rapidly",
        "rekt": "wrecked",
        "whale": "large investor",
        "diamond hands": "holding despite volatility",
        "paper hands": "selling at first sign of loss",
        "ath": "all time high",
        "atl": "all time low",
        "dyor": "do your own research",
        "ngmi": "not going to make it",
        "gm": "good morning",
        "wagmi": "we are going to make it",
        "lfg": "let's go",
        "bullish": "positive outlook",
        "bearish": "negative outlook",
    }

    def __init__(
        self,
        remove_urls: bool = True,
        remove_mentions: bool = True,
        remove_hashtags: bool = False,
        lowercase: bool = True,
        remove_emojis: bool = False,
        expand_slang: bool = True,
    ):
        """Initialize text processor with configuration.

        Args:
            remove_urls: Remove URLs from text
            remove_mentions: Remove @mentions from text
            remove_hashtags: Remove hashtags from text
            lowercase: Convert text to lowercase
            remove_emojis: Remove emojis from text
            expand_slang: Expand crypto slang terms
        """
        self.remove_urls = remove_urls
        self.remove_mentions = remove_mentions
        self.remove_hashtags = remove_hashtags
        self.lowercase = lowercase
        self.remove_emojis = remove_emojis
        self.expand_slang = expand_slang

        # Compile regex patterns
        self.url_pattern = re.compile(
            r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
        )
        self.mention_pattern = re.compile(r"@\w+")
        self.hashtag_pattern = re.compile(r"#\w+")
        self.emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE,
        )
        self.whitespace_pattern = re.compile(r"\s+")

    def clean(self, text: str) -> str:
        """Clean and preprocess text.

        Args:
            text: Raw text to clean

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove URLs
        if self.remove_urls:
            text = self.url_pattern.sub("", text)

        # Remove mentions
        if self.remove_mentions:
            text = self.mention_pattern.sub("", text)

        # Process hashtags (remove # but keep word, or remove entirely)
        if self.remove_hashtags:
            text = self.hashtag_pattern.sub("", text)
        else:
            text = re.sub(r"#(\w+)", r"\1", text)

        # Remove emojis
        if self.remove_emojis:
            text = self.emoji_pattern.sub("", text)

        # Normalize unicode
        text = unicodedata.normalize("NFKC", text)

        # Lowercase
        if self.lowercase:
            text = text.lower()

        # Expand crypto slang
        if self.expand_slang:
            text = self._expand_slang(text)

        # Normalize whitespace
        text = self.whitespace_pattern.sub(" ", text).strip()

        return text

    def _expand_slang(self, text: str) -> str:
        """Expand crypto slang terms in text."""
        words = text.split()
        expanded = []
        for word in words:
            clean_word = word.lower().strip(string.punctuation)
            if clean_word in self.CRYPTO_SLANG:
                expanded.append(self.CRYPTO_SLANG[clean_word])
            else:
                expanded.append(word)
        return " ".join(expanded)

    def extract_hashtags(self, text: str) -> List[str]:
        """Extract hashtags from text.

        Args:
            text: Raw text

        Returns:
            List of hashtags (without # symbol)
        """
        hashtags = self.hashtag_pattern.findall(text)
        return [tag[1:].lower() for tag in hashtags]

    def extract_mentions(self, text: str) -> List[str]:
        """Extract @mentions from text.

        Args:
            text: Raw text

        Returns:
            List of mentions (without @ symbol)
        """
        mentions = self.mention_pattern.findall(text)
        return [mention[1:].lower() for mention in mentions]

    def extract_cryptocurrencies(self, text: str) -> List[str]:
        """Extract cryptocurrency mentions from text.

        Args:
            text: Raw text

        Returns:
            List of cryptocurrency names mentioned
        """
        text_lower = text.lower()
        found = []

        for crypto, aliases in self.CRYPTO_ALIASES.items():
            for alias in aliases:
                if re.search(rf"\b{re.escape(alias)}\b", text_lower):
                    if crypto not in found:
                        found.append(crypto)
                    break

        return found

    def tokenize(self, text: str) -> List[str]:
        """Simple tokenization of text.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        cleaned = self.clean(text)
        return cleaned.split()

    def get_word_count(self, text: str) -> int:
        """Get word count of text."""
        return len(self.tokenize(text))
