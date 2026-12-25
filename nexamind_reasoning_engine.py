class NexaMindReasoningEngine:
    REASONING_TYPES = {
        "comparison": [
            "তুলনা", "পার্থক্য", "কোনটি ভালো",
            "কোনটা ভালো", "compare"
        ],
        "cause_effect": [
            "কেন", "কারণ", "ফলে", "কী কারণে"
        ],
        "planning": [
            "পরিকল্পনা", "কীভাবে শুরু",
            "কীভাবে করব", "ধাপ"
        ],
        "explanation": [
            "ব্যাখ্যা", "বুঝিয়ে", "বুঝিয়ে",
            "কীভাবে কাজ"
        ],
        "calculation": [
            "হিসাব", "যোগ", "বিয়োগ", "গুণ", "ভাগ"
        ]
    }

    def __init__(self, intent_engine=None):
        if intent_engine is not None:
            if not hasattr(intent_engine, "analyze"):
                raise TypeError("Invalid intent engine")

        self.intent_engine = intent_engine
        self.last_result = None
        self.total_analyses = 0

    def detect_reasoning_type(self, message):
        text = message.strip().lower()

        for reasoning_type, keywords in self.REASONING_TYPES.items():
            for keyword in keywords:
                if keyword in text:
                    return reasoning_type

        return "general"

    def create_steps(self, reasoning_type):
        steps = {
            "comparison": [
                "তুলনার বিষয়গুলো শনাক্ত করা",
                "প্রতিটি বিষয়ের বৈশিষ্ট্য বিশ্লেষণ করা",
                "মিল ও পার্থক্য নির্ধারণ করা",
                "প্রাপ্ত তথ্যের ভিত্তিতে সিদ্ধান্ত নেওয়া"
            ],
            "cause_effect": [
                "ঘটনা বা সমস্যাটি শনাক্ত করা",
                "সম্ভাব্য কারণগুলো চিহ্নিত করা",
                "কারণ ও ফলাফলের সম্পর্ক বিশ্লেষণ করা",
                "প্রমাণ অনুযায়ী সিদ্ধান্ত নেওয়া"
            ],
            "planning": [
                "লক্ষ্য নির্ধারণ করা",
                "প্রয়োজনীয় কাজগুলো চিহ্নিত করা",
                "কাজগুলো সঠিক ক্রমে সাজানো",
                "সম্ভাব্য বাধা বিবেচনা করা"
            ],
            "explanation": [
                "বিষয়টি শনাক্ত করা",
                "মূল ধারণাগুলো আলাদা করা",
                "ধাপে ধাপে সম্পর্ক ব্যাখ্যা করা",
                "সহজ ভাষায় উপস্থাপন করা"
            ],
            "calculation": [
                "প্রদত্ত সংখ্যাগুলো শনাক্ত করা",
                "প্রয়োজনীয় গাণিতিক প্রক্রিয়া নির্ধারণ করা",
                "হিসাব যাচাই করা",
                "ফলাফল উপস্থাপন করা"
            ],
            "general": [
                "প্রশ্নের মূল বিষয় শনাক্ত করা",
                "প্রাসঙ্গিক তথ্য সংগ্রহ করা",
                "তথ্যগুলো বিশ্লেষণ করা",
                "যাচাই করে সিদ্ধান্ত নেওয়া"
            ]
        }

        return steps.get(reasoning_type, steps["general"])

    def analyze(self, message):
        if not isinstance(message, str) or not message.strip():
            return {
                "success": False,
                "message": "",
                "reasoning_type": "unknown",
                "intent": "unknown",
                "steps": [],
                "has_context": False
            }

        message = message.strip()

        reasoning_type = self.detect_reasoning_type(message)

        intent = "unknown"
        has_context = False

        if self.intent_engine is not None:
            intent_data = self.intent_engine.analyze(message)

            intent = intent_data.get("intent", "unknown")
            has_context = intent_data.get("has_context", False)

        result = {
            "success": True,
            "message": message,
            "reasoning_type": reasoning_type,
            "intent": intent,
            "steps": self.create_steps(reasoning_type),
            "has_context": has_context
        }

        self.last_result = result
        self.total_analyses += 1

        return result

    def get_status(self):
        return {
            "engine": "NexaMind Reasoning Engine",
            "total_analyses": self.total_analyses,
            "has_last_result": self.last_result is not None,
            "intent_engine_connected": self.intent_engine is not None
        }

    def reset(self):
        self.last_result = None
        self.total_analyses = 0
        return True
