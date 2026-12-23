class NexaMindDatasetValidator:

    def validate_text(self, text):
        errors = []

        if not isinstance(text, str):
            errors.append("Invalid text type")
            return {"valid": False, "errors": errors}

        if not text.strip():
            errors.append("Empty text")

        if len(text) > 100000:
            errors.append("Text is too long")

        return {
            "valid": len(errors) == 0,
            "errors": errors
        }

    def validate_dataset(self, texts):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Dataset must be a list or tuple")

        valid_texts = []
        invalid_items = []

        for index, text in enumerate(texts):
            result = self.validate_text(text)

            if result["valid"]:
                valid_texts.append(text)
            else:
                invalid_items.append({
                    "index": index,
                    "errors": result["errors"]
                })

        return {
            "valid": len(invalid_items) == 0,
            "total": len(texts),
            "valid_count": len(valid_texts),
            "invalid_count": len(invalid_items),
            "valid_texts": valid_texts,
            "invalid_items": invalid_items
        }

    def get_statistics(self, result):
        if not isinstance(result, dict):
            raise TypeError("Result must be a dictionary")

        return {
            "total": result["total"],
            "valid": result["valid_count"],
            "invalid": result["invalid_count"]
        }
