
from datetime import datetime


class NexaMindKnowledgeValidator:

    def validate(self, question, answer):
        errors = []

        if not isinstance(question, str) or not question.strip():
            errors.append("প্রশ্ন খালি রাখা যাবে না।")

        if not isinstance(answer, str) or not answer.strip():
            errors.append("উত্তর খালি রাখা যাবে না।")

        if isinstance(question, str) and len(question) > 2000:
            errors.append("প্রশ্নটি অনেক বড়।")

        if isinstance(answer, str) and len(answer) > 10000:
            errors.append("উত্তরটি অনেক বড়।")

        return {
            "valid": len(errors) == 0,
            "errors": errors
        }

    def create_review_record(self, question, answer, source="user"):
        result = self.validate(question, answer)

        if not result["valid"]:
            return None

        return {
            "question": question.strip(),
            "answer": answer.strip(),
            "source": source,
            "status": "pending_review",
            "reviewed": False,
            "created_at": datetime.now().isoformat()
        }

    def approve_record(self, record):
        if not isinstance(record, dict):
            return False

        if not record.get("question") or not record.get("answer"):
            return False

        record["status"] = "approved"
        record["reviewed"] = True
        record["reviewed_at"] = datetime.now().isoformat()

        return True

    def reject_record(self, record, reason=""):
        if not isinstance(record, dict):
            return False

        record["status"] = "rejected"
        record["reviewed"] = True
        record["rejection_reason"] = reason
        record["reviewed_at"] = datetime.now().isoformat()

        return True

    def is_approved(self, record):
        return (
            isinstance(record, dict)
            and record.get("status") == "approved"
            and record.get("reviewed") is True
        )
