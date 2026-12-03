import math as m

learning_rate = 0.1

inputs = [2, 3, 5, 7]

weights = [0.5, 0.8, 0.2, 0.9]

bias = 1

def Activated_Neuron(x, w, bias):
    z = [0] * len(x)
    for i in range(len(x)):
        z[i] = x[i] * w[i]
    z = sum(z) + bias
    return 1 / (1 + m.exp(-z))

def Loss(prediction, target):
    return (prediction - target) ** 2

target = 1

print(Loss(Activated_Neuron(inputs, weights, bias), target))

for epoch in range(250):
    prediction = Activated_Neuron(inputs, weights, bias)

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
    new_bias = bias - learning_rate * bias_gradient

    new_weights = []
    for i in range(len(weights)):
        new_weights.append(weights[i] - learning_rate * weight_gradients[i])

    weights = new_weights
    bias = new_bias

    print(Loss(Activated_Neuron(inputs, weights, bias), target))