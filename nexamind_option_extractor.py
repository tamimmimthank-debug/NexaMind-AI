import re


class NexaMindOptionExtractor:
    def __init__(self):
        self.total_extractions = 0
        self.last_extraction = None

    def extract(self, message):
        if not isinstance(message, str) or not message.strip():
            return {
                "success": False,
                "options": [],
                "error": "Invalid message"
            }

        text = message.strip()

        patterns = [
            r"(?:অপশন|বিকল্প)\s*[১-৯0-9]+\s*[:.)-]\s*([^,;\n]+)",
            r"(?:option)\s*[1-9]\s*[:.)-]\s*([^,;\n]+)",
        ]

        options = []

        for pattern in patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            options.extend(
                item.strip(" .।")
                for item in matches
                if item.strip(" .।")
            )

        if not options:
            separators = [
                r"\s+নাকি\s+",
                r"\s+অথবা\s+",
                r"\s+বা\s+",
                r"\s+or\s+",
                r"\s+versus\s+",
                r"\s+vs\.?\s+"
            ]

            for separator in separators:
                parts = re.split(
                    separator,
                    text,
                    flags=re.IGNORECASE
                )

                if len(parts) == 2:
                    options = [
                        part.strip(" ?।,.")
                        for part in parts
                        if part.strip(" ?।,.")
                    ]
                    break

        unique_options = []
        for option in options:
            if option not in unique_options:
                unique_options.append(option)

        result = {
            "success": len(unique_options) >= 2,
            "options": unique_options,
            "count": len(unique_options),
            "error": None if len(unique_options) >= 2
            else "Could not identify at least two options"
        }

        self.total_extractions += 1
        self.last_extraction = result

        return result

    def get_status(self):
        return {
            "total_extractions": self.total_extractions,
            "has_last_extraction": self.last_extraction is not None
        }

    def reset(self):
        self.total_extractions = 0
        self.last_extraction = None
        return True
