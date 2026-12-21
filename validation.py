
import re


class NexaMindValidation:
    @staticmethod
    def validate_text(text, max_length=10000):
        if not isinstance(text, str):
            return False, "লেখা অবশ্যই টেক্সট হতে হবে।"

        text = text.strip()

        if not text:
            return False, "খালি লেখা গ্রহণ করা যাবে না।"

        if len(text) > max_length:
            return False, f"লেখা সর্বোচ্চ {max_length} অক্ষরের হতে পারবে।"

        return True, text

    @staticmethod
    def validate_question(question):
        return NexaMindValidation.validate_text(question, 5000)

    @staticmethod
    def validate_answer(answer):
        return NexaMindValidation.validate_text(answer, 10000)

    @staticmethod
    def validate_category(category):
        result, value = NexaMindValidation.validate_text(category, 100)
        if not result:
            return result, value

        if not re.fullmatch(r"[\w\- ]+", value, flags=re.UNICODE):
            return False, "ক্যাটাগরিতে অনুমোদিত অক্ষর ব্যবহার করো।"

        return True, value

    @staticmethod
    def validate_rating(rating):
        if not isinstance(rating, (int, float)):
            return False, "রেটিং সংখ্যা হতে হবে।"

        if not 1 <= rating <= 5:
            return False, "রেটিং ১ থেকে ৫-এর মধ্যে হতে হবে।"

        return True, rating

    @staticmethod
    def validate_id(record_id):
        try:
            value = int(record_id)
        except (TypeError, ValueError):
            return False, "আইডি অবশ্যই পূর্ণসংখ্যা হতে হবে।"

        if value <= 0:
            return False, "আইডি শূন্যের চেয়ে বড় হতে হবে।"

        return True, value
