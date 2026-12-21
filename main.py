
"""
NexaMind AI
Independent Artificial Intelligence
Version 0.1.0
"""

from pathlib import Path


class NexaMindAI:

    def __init__(self):
        self.name = "NexaMind AI"
        self.version = "0.1.0"
        self.base_dir = Path(__file__).resolve().parent
        self.running = True

    def start(self):
        print("=" * 40)
        print("Welcome to NexaMind AI")
        print("Version:", self.version)
        print("Independent AI Engine")
        print("=" * 40)

        self.chat()

    def process(self, message):
        return "তোমার কথা গ্রহণ করেছি।"

    def chat(self):
        print("\nNexaMind AI: আসসালামু আলাইকুম!")
        print("NexaMind AI: কী নিয়ে কথা বলতে চাও?")

        while self.running:
            message = input("\nতুমি: ").strip()

            if message.lower() == "exit":
                print("NexaMind AI: বিদায়!")
                self.running = False
                break

            if message:
                print("\nNexaMind AI:", self.process(message))


if __name__ == "__main__":
    ai = NexaMindAI()
    ai.start()
