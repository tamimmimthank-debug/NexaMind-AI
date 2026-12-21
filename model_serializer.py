
import json
from pathlib import Path


class NexaMindModelSerializer:

    def save_model(self, model, file_path="data/nexa_model.json"):
        model_data = {
            "input_size": model.input_size,
            "hidden_size": model.hidden_size,
            "output_size": model.output_size,
            "weights_input_hidden": model.weights_input_hidden,
            "bias_hidden": model.bias_hidden,
            "weights_hidden_output": model.weights_hidden_output,
            "bias_output": model.bias_output
        }

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                model_data,
                file,
                ensure_ascii=False,
                indent=2
            )

        return str(path)

    def load_model(self, file_path="data/nexa_model.json"):
        from neural_network import NexaMindNeuralNetwork

        path = Path(file_path)

        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)

            model = NexaMindNeuralNetwork(
                input_size=data["input_size"],
                hidden_size=data["hidden_size"],
                output_size=data["output_size"]
            )

            model.weights_input_hidden = data["weights_input_hidden"]
            model.bias_hidden = data["bias_hidden"]
            model.weights_hidden_output = data["weights_hidden_output"]
            model.bias_output = data["bias_output"]

            return model

        except (ValueError, KeyError, TypeError, OSError):
            return None
