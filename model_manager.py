from pathlib import Path

from neural_network import NexaMindNeuralNetwork
from model_serializer import NexaMindModelSerializer
from model_health_check import NexaMindModelHealthCheck
from model_backup_manager import NexaMindModelBackupManager


class NexaMindModelManager:

    def __init__(self):
        self.serializer = NexaMindModelSerializer()
        self.health_check = NexaMindModelHealthCheck()
        self.model = None
        self.model_path = "data/nexa_model.json"
        self.backup_dir = "data/backups"

    def create_model(
        self,
        input_size=4,
        hidden_size=8,
        output_size=3
    ):
        self.model = NexaMindNeuralNetwork(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size
        )
        return self.model

    def save(self):
        if self.model is None:
            return False

        if not self.health_check.check_model(
            self.model
        )["overall_status"]:
            return False

        if Path(self.model_path).is_file():
            backup_manager = NexaMindModelBackupManager(
                self.model_path,
                self.backup_dir
            )
            backup_manager.create_backup()

        self.serializer.save_model(
            self.model,
            self.model_path
        )

        return True

    def load(self):
        if not Path(self.model_path).exists():
            return False

        loaded_model = self.serializer.load_model(
            self.model_path
        )

        if loaded_model is None:
            return False

        if not self.health_check.check_model(
            loaded_model
        )["overall_status"]:
            return False

        self.model = loaded_model
        return True

    def get_model(self):
        return self.model

    def get_status(self):
        if self.model is None:
            return "মডেল লোড করা হয়নি"

        if self.health_check.check_model(
            self.model
        )["overall_status"]:
            return "মডেল প্রস্তুত"

        return "মডেলে সমস্যা পাওয়া গেছে"
