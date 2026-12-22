
from neural_network import NexaMindNeuralNetwork
from optimizer import NexaMindSGDOptimizer
from backpropagation import NexaMindBackpropagation
from model_trainer import NexaMindModelTrainer


def expect_error(name, function, error_type=ValueError):
    try:
        function()
    except error_type:
        print("PASS:", name)
    except Exception as error:
        raise AssertionError(
            f"{name}: Unexpected {type(error).__name__}"
        ) from error
    else:
        raise AssertionError(f"{name}: Error পাওয়া যায়নি!")


def run_tests():
    print("=== NexaMind Validation Test ===")

    model = NexaMindNeuralNetwork(2, 4, 2, seed=42)
    optimizer = NexaMindSGDOptimizer(learning_rate=1.0)
    bp = NexaMindBackpropagation(learning_rate=0.1)
    trainer = NexaMindModelTrainer(model, optimizer, bp)

    dataset = [
        {"inputs": [0.0, 0.0], "targets": [1.0, 0.0]}
    ]

    expect_error("Empty Dataset", lambda: trainer.train([]))

    expect_error(
        "Missing Inputs",
        lambda: trainer.train([{"targets": [1.0, 0.0]}])
    )

    expect_error(
        "Wrong Input Size",
        lambda: trainer.train_sample([0.5], [1.0, 0.0])
    )

    expect_error(
        "Wrong Target Size",
        lambda: trainer.train_sample([0.5, 0.5], [1.0])
    )

    expect_error(
        "NaN Input",
        lambda: trainer.train_sample(
            [float("nan"), 0.5], [1.0, 0.0]
        )
    )

    expect_error(
        "Infinity Input",
        lambda: trainer.train_sample(
            [float("inf"), 0.5], [1.0, 0.0]
        )
    )

    expect_error(
        "Boolean Input",
        lambda: trainer.train_sample(
            [True, 0.5], [1.0, 0.0]
        ),
        TypeError
    )

    expect_error(
        "Zero Epoch",
        lambda: trainer.train(dataset, epochs=0)
    )

    print("\nসব Validation Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
