import re


class NexaMindDecisionPatternPredictionEngine:
    STOP_WORDS = {
        "আমি", "আমরা", "তুমি", "আপনি", "এটা", "ওটা",
        "কেন", "কিভাবে", "কোন", "কোনটা", "কি", "হবে",
        "হয়েছে", "হয়েছে", "জন্য", "এবং", "অথবা",
        "দিয়ে", "দিয়ে", "করে", "থেকে",
        "the", "a", "an", "is", "are", "was", "were",
        "to", "of", "in", "on", "for", "and", "or"
    }

    VALID_OUTCOMES = {
        "successful",
        "unsuccessful",
        "neutral"
    }

    def __init__(self):
        self.total_predictions = 0
        self.last_prediction = None

    def _tokens(self, text):
        if not isinstance(text, str):
            return set()

        words = re.findall(
            r"[a-zA-Z0-9_]+|[\u0980-\u09FF]+",
            text.lower()
        )

        return {
            word for word in words
            if len(word) > 1 and word not in self.STOP_WORDS
        }

    def predict(
        self,
        query,
        patterns,
        minimum_frequency=2
    ):
        self.total_predictions += 1
        self.last_prediction = None

        if not isinstance(query, str) or not query.strip():
            return {
                "success": False,
                "reason": "invalid_query"
            }

        if not isinstance(patterns, list):
            return {
                "success": False,
                "reason": "invalid_patterns"
            }

        if (
            not isinstance(minimum_frequency, int)
            or minimum_frequency < 1
        ):
            return {
                "success": False,
                "reason": "invalid_frequency"
            }

        query_tokens = self._tokens(query)

        if not query_tokens:
            return {
                "success": False,
                "reason": "no_meaningful_keywords"
            }

        outcome_scores = {
            outcome: 0
            for outcome in self.VALID_OUTCOMES
        }

        matched_patterns = []

        for pattern in patterns:
            if not isinstance(pattern, dict):
                continue

            keyword = pattern.get("keyword", "")
            frequency = pattern.get("frequency", 0)
            outcomes = pattern.get("outcomes", {})

            if not isinstance(keyword, str):
                continue

            if (
                not isinstance(frequency, int)
                or frequency < minimum_frequency
            ):
                continue

            if keyword.lower() not in query_tokens:
                continue

            if not isinstance(outcomes, dict):
                continue

            valid_counts = {}

            for outcome in self.VALID_OUTCOMES:
                count = outcomes.get(outcome, 0)

                if (
                    isinstance(count, int)
                    and count >= 0
                ):
                    valid_counts[outcome] = count
                    outcome_scores[outcome] += count

            if sum(valid_counts.values()) == 0:
                continue

            matched_patterns.append({
                "keyword": keyword,
                "frequency": frequency,
                "outcomes": valid_counts
            })

        total_evidence = sum(outcome_scores.values())

        if total_evidence == 0:
            result = {
                "success": True,
                "prediction_available": False,
                "prediction": "insufficient_data",
                "confidence": 0,
                "matched_patterns": [],
                "evidence_count": 0
            }

            self.last_prediction = result
            return result

        predicted_outcome = max(
            outcome_scores,
            key=outcome_scores.get
        )

        confidence = round(
            outcome_scores[predicted_outcome]
            / total_evidence * 100,
            2
        )

        result = {
            "success": True,
            "prediction_available": True,
            "prediction": predicted_outcome,
            "confidence": confidence,
            "matched_patterns": matched_patterns,
            "evidence_count": total_evidence,
            "outcome_scores": outcome_scores,
            "is_heuristic": True
        }

        self.last_prediction = result
        return result

    def get_status(self):
        return {
            "total_predictions": self.total_predictions,
            "has_last_prediction": (
                self.last_prediction is not None
            ),
            "engine_ready": True
        }

    def reset(self):
        self.total_predictions = 0
        self.last_prediction = None
        return True
