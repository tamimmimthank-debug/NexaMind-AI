class NexaMindDecisionEngine:
    def __init__(self):
        self.total_decisions = 0
        self.last_decision = None

    def evaluate_options(self, options):
        if not isinstance(options, list) or not options:
            return {
                "success": False,
                "decision": None,
                "options": [],
                "reason": "No valid options provided"
            }

        evaluated = []

        for option in options:
            if not isinstance(option, dict):
                continue

            name = option.get("name")
            advantages = option.get("advantages", [])
            disadvantages = option.get("disadvantages", [])

            if not isinstance(name, str) or not name.strip():
                continue

            if not isinstance(advantages, list):
                advantages = []

            if not isinstance(disadvantages, list):
                disadvantages = []

            score = len(advantages) - len(disadvantages)

            evaluated.append({
                "name": name.strip(),
                "advantages": advantages,
                "disadvantages": disadvantages,
                "score": score
            })

        if not evaluated:
            return {
                "success": False,
                "decision": None,
                "options": [],
                "reason": "No valid options found"
            }

        evaluated.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        best_score = evaluated[0]["score"]

        tied = [
            item for item in evaluated
            if item["score"] == best_score
        ]

        decision = tied[0]["name"] if len(tied) == 1 else None

        result = {
            "success": True,
            "decision": decision,
            "options": evaluated,
            "reason": (
                "Highest advantage score"
                if decision is not None
                else "Multiple options have equal scores"
            ),
            "confidence": (
                "low" if len(tied) > 1 else "basic"
            )
        }

        self.total_decisions += 1
        self.last_decision = result

        return result

    def compare(self, option_a, option_b):
        return self.evaluate_options([
            option_a,
            option_b
        ])

    def get_status(self):
        return {
            "engine": "NexaMind Decision Engine",
            "total_decisions": self.total_decisions,
            "has_last_decision": self.last_decision is not None
        }

    def reset(self):
        self.total_decisions = 0
        self.last_decision = None
        return True
