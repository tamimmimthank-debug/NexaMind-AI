from nexamind_decision_integration_engine import (
    NexaMindDecisionIntegrationEngine
)


class NexaMindDecisionConversationEngine:
    def __init__(self):
        self.integration = NexaMindDecisionIntegrationEngine()
        self.pending_message = None
        self.pending_options = []
        self.total_conversations = 0
        self.last_response = None

    def process(self, message, evaluated_options=None):
        if not isinstance(message, str) or not message.strip():
            return {
                "success": False,
                "error": "Invalid message"
            }

        if self.pending_message is None:
            result = self.integration.process(message)

            if not result.get("success"):
                return result

            if result.get("ready"):
                self.total_conversations += 1
                self.last_response = result
                return result

            self.pending_message = message
            self.pending_options = result["options"]

            response = {
                "success": True,
                "ready": False,
                "stage": "waiting_for_details",
                "options": self.pending_options,
                "message": (
                    "প্রতিটি বিকল্পের সুবিধা ও অসুবিধা "
                    "জানাও। তারপর আমি তুলনা করে সিদ্ধান্তের "
                    "যুক্তি ব্যাখ্যা করতে পারব।"
                )
            }

            self.last_response = response
            return response

        if evaluated_options is None:
            return {
                "success": True,
                "ready": False,
                "stage": "waiting_for_details",
                "options": self.pending_options,
                "message": (
                    "প্রতিটি বিকল্পের জন্য name, advantages "
                    "এবং disadvantages তথ্য প্রয়োজন।"
                )
            }

        if not isinstance(evaluated_options, list):
            return {
                "success": False,
                "error": "Invalid option details"
            }

        result = self.integration.process(
            self.pending_message,
            evaluated_options
        )

        if result.get("success"):
            self.total_conversations += 1
            self.pending_message = None
            self.pending_options = []

        self.last_response = result
        return result

    def get_status(self):
        return {
            "total_conversations": self.total_conversations,
            "waiting_for_details": self.pending_message is not None,
            "pending_options": self.pending_options,
            "has_last_response": self.last_response is not None
        }

    def reset(self):
        self.pending_message = None
        self.pending_options = []
        self.total_conversations = 0
        self.last_response = None
        self.integration.reset()
        return True
