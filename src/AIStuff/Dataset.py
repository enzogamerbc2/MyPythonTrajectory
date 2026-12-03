import math as m

dataset = [
    [5, 3, 2, 7],
    [2, 1, 1, 2],
    [3, 1, 2, 4]
]

targets = [0, 1, 0]

# Inicialização dos parâmetros
weights = [0.5, 0.5, 0.5, 0.5]  # 4 pesos, pois cada entrada tem 4 valores
bias = 1
learning_rate = 0.1

def Activated_Neuron(x, w, bias):
    z = [0] * len(x)
    for i in range(len(x)):
        z[i] = x[i] * w[i]
    z = sum(z) + bias
    return 1 / (1 + m.exp(-z))

def Loss(prediction, target):
    return (prediction - target) ** 2

# Loop de treinamento (Épocas)
for epoch in range(1000):
    total_loss = 0
    
    # Percorre cada exemplo do dataset
    for idx in range(len(dataset)):
        inputs = dataset[idx]
        target = targets[idx]
        
        # Forward pass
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

        # Calculate new weights and bias
        bias = bias - learning_rate * bias_gradient

        new_weights = []
        for i in range(len(weights)):
            new_weights.append(weights[i] - learning_rate * weight_gradients[i])
        weights = new_weights

    # Exibe o erro médio da época a cada 25 épocas
    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"Época {epoch + 1} | Loss Média: {total_loss / len(dataset):.6f}")

# Testando as previsões finais após o treinamento
print("\n--- Resultados Finais ---")
for i in range(len(dataset)):
    pred = Activated_Neuron(dataset[i], weights, bias)
    print(f"Input: {dataset[i]} | Target: {targets[i]} | Previsão: {pred:.4f}")
