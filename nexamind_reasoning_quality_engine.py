class NexaMindReasoningQualityEngine:
    REQUIRED_FIELDS = [
        "success",
        "reasoning_type",
        "steps"
    ]

    def __init__(self):
        self.total_evaluations = 0
        self.passed_evaluations = 0
        self.last_result = None

    def evaluate(self, reasoning_result):
        if not isinstance(reasoning_result, dict):
            return {
                "valid": False,
                "score": 0,
                "issues": ["Invalid reasoning result"]
            }

        issues = []

        for field in self.REQUIRED_FIELDS:
            if field not in reasoning_result:
                issues.append("Missing field: " + field)

        if issues:
            result = {
                "valid": False,
                "score": 0,
                "issues": issues
            }
        else:
            steps = reasoning_result.get("steps")

            if not reasoning_result.get("success"):
                issues.append("Reasoning was not successful")

            if not isinstance(steps, list) or not steps:
                issues.append("Reasoning steps are missing")

            if not reasoning_result.get("reasoning_type"):
                issues.append("Reasoning type is missing")

            score = 100

            if "Reasoning steps are missing" in issues:
                score -= 40

            if "Reasoning type is missing" in issues:
                score -= 30

            if "Reasoning was not successful" in issues:
                score -= 30

            result = {
                "valid": len(issues) == 0,
                "score": max(0, score),
                "issues": issues,
                "step_count": len(steps) if isinstance(steps, list) else 0,
                "reasoning_type": reasoning_result.get(
                    "reasoning_type", "unknown"
                )
            }

        self.total_evaluations += 1

        if result["valid"]:
            self.passed_evaluations += 1

        self.last_result = result

        return result

    def get_status(self):
        return {
            "engine": "NexaMind Reasoning Quality Engine",
            "total_evaluations": self.total_evaluations,
            "passed_evaluations": self.passed_evaluations,
            "failed_evaluations": (
                self.total_evaluations - self.passed_evaluations
            ),
            "has_last_result": self.last_result is not None
        }

    def reset(self):
        self.total_evaluations = 0
        self.passed_evaluations = 0
        self.last_result = None
        return True
