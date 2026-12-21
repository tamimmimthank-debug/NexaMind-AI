
"""
NexaMind AI
Independent Artificial Intelligence
Version 0.1.1
"""

from pathlib import Path
from conversation_engine import NexaMindConversationEngine


class NexaMindAI:

    def __init__(self):
        self.name = "NexaMind AI"
        self.version = "0.1.1"
        self.base_dir = Path(__file__).resolve().parent
        self.running = True
        self.conversation = NexaMindConversationEngine()

    def start(self):
        print("=" * 40)
        print("Welcome to NexaMind AI")
        print("Version:", self.version)
        print("Independent AI Engine")
        print("=" * 40)
        self.chat()

    def process(self, message):
        return self.conversation.process(message)

    def chat(self):
        print("\nNexaMind AI: আসসালামু আলাইকুম!")
        print("NexaMind AI: কী নিয়ে কথা বলতে চাও?")
        print("বন্ধ করতে exit লিখো।")

        while self.running:
            try:
                message = input("\nতুমি: ").strip()

                if message.lower() == "exit":
                    print("NexaMind AI: বিদায়!")
                    self.running = False
                    break

                if message:
                    response = self.process(message)
                    print("\nNexaMind AI:", response)

            except (KeyboardInterrupt, EOFError):
                print("\nNexaMind AI: বিদায়!")
                self.running = False
                break


if __name__ == "__main__":
    ai = NexaMindAI()
    ai.start()
