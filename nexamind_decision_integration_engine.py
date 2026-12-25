from nexamind_option_extractor import NexaMindOptionExtractor
from nexamind_decision_execution_engine import (
    NexaMindDecisionExecutionEngine
)


class NexaMindDecisionIntegrationEngine:
    def __init__(self):
        self.extractor = NexaMindOptionExtractor()
        self.executor = NexaMindDecisionExecutionEngine()
        self.total_requests = 0
        self.last_result = None

    def process(self, message, evaluated_options=None):
        if not isinstance(message, str) or not message.strip():
            return {
                "success": False,
                "error": "Invalid message"
            }

        extraction = self.extractor.extract(message)

        if not extraction["success"]:
            return {
                "success": False,
                "error": "Could not extract two options",
                "extraction": extraction
            }

        self.total_requests += 1

        if evaluated_options is None:
            result = {
                "success": True,
                "ready": False,
                "needs_option_details": True,
                "options": extraction["options"],
                "message": "Please provide advantages and disadvantages for each option."
            }
            self.last_result = result
            return result

        if not isinstance(evaluated_options, list):
            return {
                "success": False,
                "error": "Invalid evaluated options"
            }

        supplied_names = [
            item.get("name")
            for item in evaluated_options
            if isinstance(item, dict)
        ]

        if supplied_names != extraction["options"]:
            return {
                "success": False,
                "error": "Option names do not match extracted options",
                "extracted_options": extraction["options"]
            }

        execution = self.executor.execute(
            "কোনটা ভালো হবে?",
            evaluated_options
        )

        result = {
            "success": execution["success"],
            "ready": execution["success"],
            "options": extraction["options"],
            "execution": execution
        }

        self.last_result = result
        return result

    def get_status(self):
        return {
            "total_requests": self.total_requests,
            "has_last_result": self.last_result is not None,
            "extractor": self.extractor.get_status(),
            "executor": self.executor.get_status()
        }

    def reset(self):
        self.total_requests = 0
        self.last_result = None
        self.extractor.reset()
        self.executor.reset()
        return True
