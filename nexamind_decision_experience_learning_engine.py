import re


class NexaMindDecisionExperienceLearningEngine:
    VALID_OUTCOMES = {
        "successful",
        "unsuccessful",
        "neutral"
    }

    def __init__(self):
        self.total_analyses = 0
        self.last_analysis = None

    def _tokens(self, text):
        words = re.findall(
            r"[a-zA-Z0-9_]+|[\u0980-\u09FF]+",
            str(text).lower()
        )

        stop_words = {
            "আমি", "আমরা", "তুমি", "আপনি",
            "এটা", "ওটা", "কেন", "কিভাবে",
            "কি", "হবে", "জন্য", "এবং",
            "the", "is", "are", "to", "of",
            "and", "or", "for"
        }

        return {
            word for word in words
            if len(word) > 1 and word not in stop_words
        }

    def analyze(self, question, options, lessons, minimum_evidence=2):
        if not isinstance(question, str) or not question.strip():
            return {
                "success": False,
                "reason": "invalid_question"
            }

        if not isinstance(options, list) or len(options) < 2:
            return {
                "success": False,
                "reason": "invalid_options"
            }

        if not isinstance(lessons, list):
            return {
                "success": False,
                "reason": "invalid_lessons"
            }

        if (
            not isinstance(minimum_evidence, int)
            or minimum_evidence < 1
        ):
            return {
                "success": False,
                "reason": "invalid_minimum_evidence"
            }

        question_tokens = self._tokens(question)
        results = []

        valid_lessons = [
            item for item in lessons
            if isinstance(item, dict)
            and item.get("outcome") in self.VALID_OUTCOMES
        ]

        for option in options:
            if not isinstance(option, dict):
                continue

            name = option.get("name")

            if not isinstance(name, str) or not name.strip():
                continue

            option_tokens = self._tokens(name)
            target_tokens = question_tokens | option_tokens

            successful = 0
            unsuccessful = 0
            neutral = 0
            matched = 0

            for lesson in valid_lessons:
                old_question = self._tokens(
                    lesson.get("question", "")
                )
                old_decision = self._tokens(
                    lesson.get("decision", "")
                )

                old_context = old_question | old_decision

                if not old_context:
                    continue

                overlap = target_tokens & old_context

                if not overlap:
                    continue

                matched += 1
                outcome = lesson["outcome"]

                if outcome == "successful":
                    successful += 1
                elif outcome == "unsuccessful":
                    unsuccessful += 1
                else:
                    neutral += 1

            evidence = successful + unsuccessful + neutral

            available = evidence >= minimum_evidence

            success_rate = (
                round(successful / evidence * 100, 2)
                if evidence else 0.0
            )

            results.append({
                "option": name.strip(),
                "experience_available": available,
                "evidence_count": evidence,
                "successful": successful,
                "unsuccessful": unsuccessful,
                "neutral": neutral,
                "success_rate": success_rate,
                "experience_score": (
                    round(
                        (successful - unsuccessful) / evidence,
                        4
                    )
                    if available else None
                )
            })

        if not results:
            return {
                "success": False,
                "reason": "no_valid_options"
            }

        results.sort(
            key=lambda item: (
                item["experience_available"],
                item["experience_score"]
                if item["experience_score"] is not None
                else -2,
                item["evidence_count"]
            ),
            reverse=True
        )

        available_results = [
            item for item in results
            if item["experience_available"]
        ]

        recommendation = None

        if available_results:
            best = available_results[0]

            if (
                len(available_results) == 1
                or best["experience_score"]
                > available_results[1]["experience_score"]
            ):
                recommendation = best["option"]

        result = {
            "success": True,
            "experience_available": bool(available_results),
            "recommendation": recommendation,
            "options": results,
            "minimum_evidence": minimum_evidence,
            "is_historical_evidence": True
        }

        self.total_analyses += 1
        self.last_analysis = result

        return result

    def get_summary(self):
        if self.last_analysis is None:
            return {
                "success": False,
                "reason": "analysis_not_available"
            }

        return dict(self.last_analysis)

    def get_status(self):
        return {
            "total_analyses": self.total_analyses,
            "analysis_available": self.last_analysis is not None,
            "engine_ready": True
        }

    def reset(self):
        self.total_analyses = 0
        self.last_analysis = None
        return True
