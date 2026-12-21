
"""
NexaMind AI
Independent Artificial Intelligence
Version 0.1.2
"""

from pathlib import Path
from conversation_engine import NexaMindConversationEngine


class NexaMindAI:

    def __init__(self):
        self.name = "NexaMind AI"
        self.version = "0.1.2"
        self.base_dir = Path(__file__).resolve().parent
        self.running = True
        self.conversation = NexaMindConversationEngine()

    def start(self):
        print("=" * 45)
        print("Welcome to NexaMind AI")
        print("Version:", self.version)
        print("Independent AI Engine")
        print("=" * 45)
        self.chat()

    def process(self, message):
        return self.conversation.process(message)

    def add_correction(self):
        print("\n--- নতুন সংশোধন সংরক্ষণ ---")

        question = input("প্রশ্ন: ").strip()
        wrong_answer = input("আগের ভুল উত্তর: ").strip()
        correct_answer = input("সঠিক উত্তর: ").strip()

        correction = self.conversation.record_correction(
            question,
            wrong_answer,
            correct_answer
        )

        if correction:
            print("\nসংশোধন সংরক্ষিত হয়েছে।")
            print("যাচাই করার ID:", correction["id"])
            print("এটি এখনো যাচাই করা হয়নি।")
        else:
            print("\nসংশোধন সংরক্ষণ করা যায়নি।")

    def show_pending_corrections(self):
        corrections = self.conversation.get_pending_corrections()

        if not corrections:
            print("\nযাচাইয়ের অপেক্ষায় কোনো সংশোধন নেই।")
            return

        print("\n--- যাচাইয়ের অপেক্ষায় ---")

        for item in corrections:
            print("\nID:", item.get("id"))
            print("প্রশ্ন:", item.get("question"))
            print("ভুল উত্তর:", item.get("wrong_answer"))
            print("প্রস্তাবিত সঠিক উত্তর:", item.get("correct_answer"))

    def verify_correction(self, command):
        parts = command.split(maxsplit=1)

        if len(parts) != 2:
            print("ব্যবহার: /verify সংশোধনের_ID")
            return

        correction_id = parts[1].strip()

        success = self.conversation.verify_correction(correction_id)

        if success:
            print("সংশোধন যাচাই হিসেবে অনুমোদিত হয়েছে।")
        else:
            print("এই ID-এর কোনো সংশোধন পাওয়া যায়নি।")

    def handle_command(self, message):
        if message == "/correct":
            self.add_correction()
            return True

        if message == "/pending":
            self.show_pending_corrections()
            return True

        if message.startswith("/verify"):
            self.verify_correction(message)
            return True

        return False

    def chat(self):
        print("\nNexaMind AI: আসসালামু আলাইকুম!")
        print("NexaMind AI: কী নিয়ে কথা বলতে চাও?")
        print("\nকমান্ড:")
        print("/correct = সংশোধন যোগ")
        print("/pending = অপেক্ষমাণ সংশোধন")
        print("/verify ID = সংশোধন অনুমোদন")
        print("exit = বন্ধ")

        while self.running:
            try:
                message = input("\nতুমি: ").strip()

                if message.lower() == "exit":
                    print("NexaMind AI: বিদায়!")
                    self.running = False
                    break

                if not message:
                    continue

                if self.handle_command(message):
                    continue

                response = self.process(message)
                print("\nNexaMind AI:", response)

            except (KeyboardInterrupt, EOFError):
                print("\nNexaMind AI: বিদায়!")
                self.running = False
                break


if __name__ == "__main__":
    ai = NexaMindAI()
    ai.start()
