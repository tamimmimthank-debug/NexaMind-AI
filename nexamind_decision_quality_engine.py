class NexaMindDecisionQualityEngine:
    def __init__(self):
        self.total_evaluations = 0
        self.last_assessment = None

    def evaluate(self, decision_result):
        if not isinstance(decision_result, dict):
            return self._invalid("Invalid decision result")

        if not decision_result.get("success"):
            return self._invalid("Decision was not successful")

        options = decision_result.get("options")

        if not isinstance(options, list) or not options:
            return self._invalid("No valid options available")

        if not all(isinstance(item, dict) for item in options):
            return self._invalid("Invalid option structure")

        scores = []

        for option in options:
            score = option.get("score")

            if not isinstance(score, (int, float)):
                return self._invalid("Invalid option score")

            if isinstance(score, bool):
                return self._invalid("Boolean score is not valid")

            scores.append(score)

        highest_score = max(scores)
        lowest_score = min(scores)

        tied_count = scores.count(highest_score)
        decision = decision_result.get("decision")

        if tied_count > 1:
            valid_decision = decision is None
        else:
            best_options = [
                item for item in options
                if item["score"] == highest_score
            ]
            valid_decision = (
                decision == best_options[0].get("name")
            )

        score_gap = highest_score - lowest_score

        if not valid_decision:
            quality = "invalid"
            confidence = "none"
            score = 0
        elif tied_count > 1:
            quality = "uncertain"
            confidence = "low"
            score = 50
        elif score_gap == 0:
            quality = "uncertain"
            confidence = "low"
            score = 50
        else:
            quality = "basic"
            confidence = "basic"
            score = 75

        result = {
            "success": True,
            "quality": quality,
            "quality_score": score,
            "confidence": confidence,
            "decision_valid": valid_decision,
            "option_count": len(options),
            "score_gap": score_gap,
            "reason": (
                "Decision matches the highest score"
                if valid_decision and tied_count == 1
                else "Decision requires further evaluation"
            )
        }

        self.total_evaluations += 1
        self.last_assessment = result

        return result

    def _invalid(self, reason):
        self.total_evaluations += 1

        result = {
            "success": False,
            "quality": "invalid",
            "quality_score": 0,
            "confidence": "none",
            "decision_valid": False,
            "reason": reason
        }

        self.last_assessment = result
        return result

    def get_status(self):
        return {
            "engine": "NexaMind Decision Quality Engine",
            "total_evaluations": self.total_evaluations,
            "has_last_assessment": self.last_assessment is not None
        }

    def reset(self):
        self.total_evaluations = 0
        self.last_assessment = None
        return True
