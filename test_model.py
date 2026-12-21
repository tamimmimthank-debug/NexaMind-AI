
import tempfile
from pathlib import Path

from neural_network import NexaMindNeuralNetwork
from model_serializer import NexaMindModelSerializer


def test_model():
    model = NexaMindNeuralNetwork(
        input_size=4,
        hidden_size=8,
        output_size=3
    )

    sample_input = [0.1, 0.2, 0.3, 0.4]

    output = model.forward(sample_input)

    assert output is not None, "Model forward test failed"

    serializer = NexaMindModelSerializer()

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "test_model.json"

        serializer.save_model(model, str(model_path))

        loaded_model = serializer.load_model(str(model_path))

        assert loaded_model is not None, "Model loading failed"

        assert loaded_model.input_size == model.input_size
        assert loaded_model.hidden_size == model.hidden_size
        assert loaded_model.output_size == model.output_size

    print("NexaMind AI Model Test: PASSED")


if __name__ == "__main__":
    test_model()
