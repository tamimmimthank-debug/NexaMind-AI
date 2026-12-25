class NexaMindDecisionLanguageEngine:
    def __init__(self):
        self.total_analyses = 0
        self.last_analysis = None

        self.decision_keywords = [
            "কোনটা ভালো",
            "কোনটি ভালো",
            "কোনটা বেছে",
            "কোনটি বেছে",
            "কোনটা নেব",
            "কোনটি নেব",
            "কোনটা করব",
            "কোনটি করব",
            "সিদ্ধান্ত নিতে",
            "তুলনা করে",
            "কোনটা সেরা",
            "কোনটি সেরা",
            "which is better",
            "which one",
            "choose between",
            "help me decide",
            "compare these"
        ]

    def analyze(self, message):
        if not isinstance(message, str) or not message.strip():
            return {
                "success": False,
                "requires_decision": False,
                "reason": "Empty or invalid message"
            }

        text = message.strip().lower()

        matches = [
            keyword
            for keyword in self.decision_keywords
            if keyword in text
        ]

        requires_decision = bool(matches)

        result = {
            "success": True,
            "requires_decision": requires_decision,
            "matched_keywords": matches,
            "message": message.strip(),
            "reason": (
                "Possible decision request detected"
                if requires_decision
                else "No decision request detected"
            )
        }

        self.total_analyses += 1
        self.last_analysis = result

        return result

    def get_status(self):
        return {
            "engine": "NexaMind Decision Language Engine",
            "total_analyses": self.total_analyses,
            "has_last_analysis": self.last_analysis is not None
        }

    def reset(self):
        self.total_analyses = 0
        self.last_analysis = None
        return True
