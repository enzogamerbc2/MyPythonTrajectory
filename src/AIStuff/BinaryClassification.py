import math as m

def Activated_Neuron(x, w, bias):
    z = [0] * len(x)
    for i in range(len(x)):
        z[i] = x[i] * w[i]
    z = sum(z) + bias
    return 1 / (1 + m.exp(-z))

def Loss(prediction, target):
    return (prediction - target) ** 2

def Normalize(data):
    min_values = [1, 12]
    max_values = [9, 91]
    return [(x - min_val) / (max_val - min_val) for x, min_val, max_val in zip(data, min_values, max_values)]



# Data and normalization
training_dataset = [
    [1, 20],
    [2, 30],
    [3, 40],
    [4, 50],
    [5, 60],
    [6, 70],
    [7, 80],
    [8, 90],
    [2, 80],
    [3, 75],
    [5, 30],
    [7, 40],
    [1, 90],
    [6, 50],
    [4, 85],
    [8, 30]
]

test_dataset = [
    [2, 20],
    [3, 90],
    [5, 45],
    [6, 85],
    [7, 25],
    [4, 70]
]

training_targets = [
    0, 0, 0, 0,
    1, 1, 1, 1,
    1, 1, 0, 1,
    0, 1, 1, 0
]
test_targets = [0, 1, 0, 1, 0, 1]

n_training_dataset = []

for data in training_dataset:
    n_training_dataset.append(Normalize(data))

n_test_dataset = []

for data in test_dataset:
    n_test_dataset.append(Normalize(data))

# Misc. lists
training_predictions = []
test_predictions = []

targets = training_targets + test_targets
targets = [*training_targets, *test_targets]

# Hyperparameters and initialization
weights = [0.5, 0.5]  # 2 weights, since each input has 2 values
bias = 0.0
learning_rate = 0.5    # Learning rate tuned for fast convergence

print("-" * 40)

# Training loop (Stochastic Gradient Descent)
for epoch in range(1000):
    total_loss = 0
    
    # Iterate over each sample in the dataset and its respective target
    for inputs, target in zip(n_training_dataset, training_targets):
        prediction = Activated_Neuron(inputs, weights, bias)
        total_loss += Loss(prediction, target)

        # Derivatives
        sigmoid_derivative = prediction * (1 - prediction)
        loss_derivative = 2 * (prediction - target)
        bias_derivative = 1

        # Gradients
        gradient = loss_derivative * sigmoid_derivative
        bias_gradient = bias_derivative * gradient

        # Calculate weight gradients
        weight_gradients = []
        for i in range(len(inputs)):
            weight_gradients.append(gradient * inputs[i])

        # Update weights and bias
        bias = bias - learning_rate * bias_gradient

        new_weights = []
        for i in range(len(weights)):
            new_weights.append(weights[i] - learning_rate * weight_gradients[i])
        weights = new_weights

    # Display average loss every 25 epochs to track progress
    if epoch % 25 == 0 or epoch == 249:
        avg_loss = total_loss / len(n_training_dataset)
        print(f"Epoch {epoch:3d} | Average Loss: {avg_loss:.6f}")

# Testing final predictions
print("-" * 20 + " Training Predictions " + "-" * 20)
for raw_input, norm_input, target in zip(training_dataset, n_training_dataset, training_targets):
    pred = Activated_Neuron(norm_input, weights, bias)
    print(f"Input: {raw_input} | Target: {target} | Predicted: {pred:.4f}")

# Final training/test
print("-" * 20 + " Testing Predictions " + "-" * 21)
for raw_input, norm_input, target in zip(
    test_dataset,
    n_test_dataset,
    test_targets
):
    prediction = Activated_Neuron(norm_input, weights, bias)
    print(f"Input: {raw_input} | Target: {target} | Predicted: {prediction:.4f}")

# Adding predictions to the list for further analysis
for i in range(len(training_dataset)):
    prediction = Activated_Neuron(n_training_dataset[i], weights, bias)
    training_predictions.append(prediction)

for i in range(len(test_dataset)):
    prediction = Activated_Neuron(n_test_dataset[i], weights, bias)
    test_predictions.append(prediction)

def Accuracy(predictions, targets):
    correct_predictions = 0
    for pred, target in zip(predictions, targets):
        if (pred >= 0.5 and target == 1) or (pred < 0.5 and target == 0):
            correct_predictions += 1
    return (correct_predictions / len(targets)) * 100

print("-" * 26 + " Accuracy " + "-" * 27)
print(f"Training Accuracy: {Accuracy(training_predictions, training_targets):.4f}")
print(f"Testing Accuracy: {Accuracy(test_predictions, test_targets):.4f}")