from nexamind_decision_memory_engine import NexaMindDecisionMemoryEngine
from nexamind_decision_conversation_engine import NexaMindDecisionConversationEngine
from nexamind_decision_memory_retrieval_engine import NexaMindDecisionMemoryRetrievalEngine
from nexamind_decision_learning_engine import NexaMindDecisionLearningEngine
from nexamind_decision_pattern_learning_engine import NexaMindDecisionPatternLearningEngine
from nexamind_decision_pattern_prediction_engine import NexaMindDecisionPatternPredictionEngine
from nexamind_decision_prediction_quality_engine import NexaMindDecisionPredictionQualityEngine
from nexamind_decision_experience_analysis_engine import NexaMindDecisionExperienceAnalysisEngine


class NexaMindDecisionMemoryIntegration:
    def __init__(
        self,
        memory_path="data/decision_memory.json",
        learning_path="data/decision_learning.json"
    ):
        self.memory = NexaMindDecisionMemoryEngine(memory_path)
        self.conversation = NexaMindDecisionConversationEngine()
        self.retrieval = NexaMindDecisionMemoryRetrievalEngine()
        self.learning = NexaMindDecisionLearningEngine(learning_path)
        self.patterns = NexaMindDecisionPatternLearningEngine()
        self.predictor = NexaMindDecisionPatternPredictionEngine()
        self.quality = NexaMindDecisionPredictionQualityEngine()
        self.experience_analysis = NexaMindDecisionExperienceAnalysisEngine()
        self.last_memory_saved = False

    def process(self, message, evaluated_options=None):
        original_question = self.conversation.pending_message or message

        result = self.conversation.process(message, evaluated_options)
        self.last_memory_saved = False

        if not result.get("success") or not result.get("ready"):
            return result

        execution = result.get("execution", {})
        decision_data = execution.get("decision", {})
        selected = decision_data.get("decision")
        options = decision_data.get("options", [])

        if isinstance(selected, str) and selected.strip():
            saved = self.memory.remember(
                original_question,
                selected,
                options
            )
            result["memory_saved"] = saved
            self.last_memory_saved = saved
        else:
            result["memory_saved"] = False

        return result

    def recall(self, keyword=None):
        if keyword is None:
            return self.memory.recall()
        return self.retrieval.retrieve(keyword, self.memory.recall())

    def retrieve(self, query, limit=5, minimum_score=None):
        return self.retrieval.retrieve(
            query,
            self.memory.recall(),
            limit=limit,
            minimum_score=minimum_score
        )

    def record_feedback(self, decision_id, outcome, lesson):
        if not isinstance(decision_id, int) or decision_id < 1:
            return False

        decision_record = next(
            (
                item for item in self.memory.recall()
                if item.get("id") == decision_id
            ),
            None
        )

        if decision_record is None:
            return False

        return self.learning.learn(
            decision_id=decision_id,
            question=decision_record.get("question", ""),
            decision=decision_record.get("decision", ""),
            outcome=outcome,
            lesson=lesson
        )

    def record_outcome(self, decision_id, outcome, lesson):
        if not isinstance(decision_id, int) or decision_id < 1:
            return {"success": False, "reason": "invalid_decision_id"}

        decision_record = next(
            (
                item for item in self.memory.recall()
                if item.get("id") == decision_id
            ),
            None
        )

        if decision_record is None:
            return {"success": False, "reason": "decision_not_found"}

        question = decision_record.get("question", "")
        prediction = self.predict_outcome(question)

        feedback_saved = self.record_feedback(
            decision_id,
            outcome,
            lesson
        )

        if not feedback_saved:
            return {
                "success": False,
                "reason": "feedback_save_failed",
                "prediction": prediction
            }

        evaluation = self.evaluate_prediction(prediction, outcome)

        return {
            "success": True,
            "decision_id": decision_id,
            "feedback_saved": True,
            "prediction": prediction,
            "evaluation": evaluation
        }

    def retrieve_lessons(self, keyword=None):
        return self.learning.recall(keyword)

    def get_patterns(self, minimum_frequency=2):
        return self.patterns.analyze(
            self.learning.recall(),
            minimum_frequency
        )

    def predict_outcome(self, query, minimum_frequency=2):
        learned_patterns = self.patterns.analyze(
            self.learning.recall(),
            minimum_frequency
        )
        return self.predictor.predict(
            query,
            learned_patterns,
            minimum_frequency
        )

    def evaluate_prediction(self, prediction, actual_outcome):
        return self.quality.evaluate(prediction, actual_outcome)

    def get_prediction_accuracy(self):
        return self.quality.get_accuracy()

    def get_prediction_history(self, limit=10):
        return self.quality.get_history(limit)

    def analyze_experiences(self):
        return self.experience_analysis.analyze(
            self.learning.recall()
        )

    def get_experience_analysis(self):
        return self.experience_analysis.get_summary()

    def get_latest(self):
        return self.memory.get_latest()

    def get_status(self):
        return {
            "memory": self.memory.get_status(),
            "conversation": self.conversation.get_status(),
            "retrieval": self.retrieval.get_status(),
            "learning": self.learning.get_status(),
            "patterns": self.patterns.get_status(),
            "prediction": self.predictor.get_status(),
            "quality": self.quality.get_status(),
            "experience_analysis": self.experience_analysis.get_status(),
            "last_memory_saved": self.last_memory_saved
        }

    def reset(self):
        self.conversation.reset()
        self.retrieval.reset_search_state()
        self.patterns.reset()
        self.predictor.reset()
        self.quality.reset()
        self.experience_analysis.reset()
        self.last_memory_saved = False
        return True
