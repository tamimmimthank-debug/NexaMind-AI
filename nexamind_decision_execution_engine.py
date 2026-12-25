from nexamind_decision_engine import NexaMindDecisionEngine
from nexamind_decision_quality_engine import NexaMindDecisionQualityEngine
from nexamind_decision_language_engine import NexaMindDecisionLanguageEngine


class NexaMindDecisionExecutionEngine:
    def __init__(self):
        self.decision = NexaMindDecisionEngine()
        self.quality = NexaMindDecisionQualityEngine()
        self.language = NexaMindDecisionLanguageEngine()

        self.total_executions = 0
        self.last_execution = None

    def analyze_request(self, message):
        return self.language.analyze(message)

    def execute(self, message, options=None):
        if not isinstance(message, str) or not message.strip():
            return {
                "success": False,
                "error": "Invalid message"
            }

        detection = self.analyze_request(message)

        if not detection.get("requires_decision", False):
            return {
                "success": False,
                "error": "No decision request detected",
                "detection": detection
            }

        if not isinstance(options, list) or len(options) < 2:
            return {
                "success": False,
                "error": "At least two options are required",
                "detection": detection
            }

        decision_result = self.decision.evaluate_options(options)
        quality_result = self.quality.evaluate(decision_result)

        self.total_executions += 1

        self.last_execution = {
            "success": True,
            "detection": detection,
            "decision": decision_result,
            "quality": quality_result
        }

        return self.last_execution

    def get_status(self):
        return {
            "total_executions": self.total_executions,
            "has_last_execution": self.last_execution is not None
        }

    def reset(self):
        self.total_executions = 0
        self.last_execution = None
        return True
