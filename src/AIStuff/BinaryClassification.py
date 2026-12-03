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
    min_values = [1, 40]
    max_values = [6, 90]
    return [(x - min_val) / (max_val - min_val) for x, min_val, max_val in zip(data, min_values, max_values)]

# Data and normalization
dataset = [
    [1, 40],
    [2, 50],
    [3, 60],
    [4, 70],
    [5, 80],
    [6, 90]
]

targets = [0, 0, 1, 1, 1, 0]

normalized_dataset = []
for i in range(len(dataset)):
    normalized_dataset.append(Normalize(dataset[i]))
    print(f"Normalized data point {i}: {normalized_dataset[i]}")

# Hyperparameters and initialization
weights = [0.5, 0.5]  # 2 weights, since each input has 2 values
bias = 0.0
learning_rate = 0.5    # Learning rate tuned for fast convergence

print("-" * 40)

# Training loop (Stochastic Gradient Descent)
for epoch in range(250):
    total_loss = 0
    
    # Iterate over each sample in the dataset and its respective target
    for inputs, target in zip(normalized_dataset, targets):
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
        avg_loss = total_loss / len(normalized_dataset)
        print(f"Epoch {epoch:3d} | Loss Média: {avg_loss:.6f}")

# Testing final predictions
print("-" * 40)
for raw_input, norm_input, target in zip(dataset, normalized_dataset, targets):
    pred = Activated_Neuron(norm_input, weights, bias)
    print(f"Entrada: {raw_input} | Esperado: {target} | Previsto: {pred:.4f}")
