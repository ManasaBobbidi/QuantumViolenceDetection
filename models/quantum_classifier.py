import pennylane as qml
import numpy as np

n_qubits = 4

dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def quantum_circuit(inputs,weights):

    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)

    for i in range(n_qubits):
        qml.RZ(weights[i], wires=i)

    return qml.expval(qml.PauliZ(0))


class QuantumClassifier:

    def __init__(self):

        self.weights = np.random.randn(4)

    def predict(self,features):

        result = quantum_circuit(features,self.weights)

        probability = (result + 1) / 2

        return probability