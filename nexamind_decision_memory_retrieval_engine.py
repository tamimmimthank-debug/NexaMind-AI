import re


class NexaMindDecisionMemoryRetrievalEngine:
    def __init__(self, minimum_score=0.15):
        self.minimum_score = float(minimum_score)
        self.total_searches = 0
        self.last_results = []

        self.stop_words = {
            "আমি", "আমার", "তুমি", "তোমার", "কি", "কী",
            "কেন", "কোন", "কোনটা", "ছিল", "হবে", "হয়",
            "হয়", "নাকি", "এবং", "বা", "জন্য", "একটা",
            "একটি", "সেটা", "সেটি", "আগের", "সিদ্ধান্ত",
            "the", "is", "are", "was", "were", "what",
            "which", "when", "where", "why", "how", "my",
            "i", "we", "you", "and", "or", "a", "an"
        }

    def _tokens(self, text):
        if not isinstance(text, str):
            return set()

        words = re.findall(
            r"[a-zA-Z0-9\u0980-\u09FF]+",
            text.lower()
        )

        return {
            word for word in words
            if len(word) > 1
            and word not in self.stop_words
        }

    def _record_text(self, record):
        parts = [
            record.get("question", ""),
            record.get("decision", "")
        ]

        options = record.get("options", [])

        if isinstance(options, list):
            for option in options:
                if isinstance(option, dict):
                    parts.append(option.get("name", ""))
                    parts.extend(
                        option.get("advantages", [])
                        if isinstance(
                            option.get("advantages", []), list
                        ) else []
                    )
                    parts.extend(
                        option.get("disadvantages", [])
                        if isinstance(
                            option.get("disadvantages", []), list
                        ) else []
                    )
                elif isinstance(option, str):
                    parts.append(option)

        return " ".join(
            str(part) for part in parts
            if isinstance(part, (str, int, float))
        )

    def _score(self, query, record):
        query_tokens = self._tokens(query)

        if not query_tokens:
            return 0.0

        record_text = self._record_text(record)
        record_tokens = self._tokens(record_text)

        if not record_tokens:
            return 0.0

        matched = query_tokens.intersection(record_tokens)
        score = len(matched) / len(query_tokens)

        if query.strip().lower() in record_text.lower():
            score = min(1.0, score + 0.25)

        return round(score, 4)

    def retrieve(
        self,
        query,
        records,
        limit=5,
        minimum_score=None
    ):
        self.total_searches += 1

        if not isinstance(query, str) or not query.strip():
            self.last_results = []
            return []

        if not isinstance(records, list):
            self.last_results = []
            return []

        threshold = (
            self.minimum_score
            if minimum_score is None
            else float(minimum_score)
        )

        if not isinstance(limit, int) or limit < 1:
            self.last_results = []
            return []

        results = []

        for record in records:
            if not isinstance(record, dict):
                continue

            score = self._score(query, record)

            if score >= threshold:
                item = dict(record)
                item["retrieval_score"] = score
                results.append(item)

        results.sort(
            key=lambda item: (
                item["retrieval_score"],
                item.get("created_at", "")
            ),
            reverse=True
        )

        self.last_results = results[:limit]
        return list(self.last_results)

    def get_status(self):
        return {
            "total_searches": self.total_searches,
            "last_result_count": len(self.last_results),
            "minimum_score": self.minimum_score
        }

    def reset_search_state(self):
        self.last_results = []
        return True
