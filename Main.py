import numpy as np

# Funções de Ativação e Derivadas

def sigmoid(x):
    """Função de Ativação Sigmoide: f(x) = 1 / (1 + e^(-x))"""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(output):
    """Derivada da Sigmoide (dada a saída/ativação)"""
    return output * (1 - output)

def relu(x):
    """Função de Ativação ReLU: f(x) = max(0, x)"""
    return np.maximum(0, x)

def relu_derivative(output):
    """Derivada da ReLU (dada a saída/ativação)"""
    return np.where(output > 0, 1, 0)

# Classe da Rede Neural

class NeuralNetwork:
    """Implementação da Rede Neural com Backpropagation a partir do zero."""

    def __init__(self, input_size, hidden_size, output_size, activation='sigmoid', learning_rate=0.1):
        """
        Inicializa a estrutura da rede e os pesos.

        Args:
            input_size (int): Número de neurônios na camada de entrada.
            hidden_size (int): Número de neurônios na camada oculta.
            output_size (int): Número de neurônios na camada de saída.
            activation (str): Função de ativação ('sigmoid' ou 'relu').
            learning_rate (float): Taxa de aprendizado (eta).
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        # Configuração da função de ativação
        if activation == 'sigmoid':
            self.activation = sigmoid
            self.activation_derivative = sigmoid_derivative
        elif activation == 'relu':
            self.activation = relu
            self.activation_derivative = relu_derivative
        else:
            raise ValueError("Função de ativação não suportada.")

        # Inicialização dos pesos e bias (Usando He ou Xavier, dependendo da ativação)
        # Weights_ih: pesos da camada de entrada para a oculta (input_size x hidden_size)
        # Weights_ho: pesos da camada oculta para a saída (hidden_size x output_size)
        
        # Inicialização He (para ReLU) ou Xavier (para Sigmoid)
        factor_ih = 2.0 / input_size if activation == 'relu' else 1.0 / np.sqrt(input_size)
        factor_ho = 2.0 / hidden_size if activation == 'relu' else 1.0 / np.sqrt(hidden_size)

        self.weights_ih = np.random.randn(input_size, hidden_size) * factor_ih
        self.bias_h = np.zeros((1, hidden_size))

        self.weights_ho = np.random.randn(hidden_size, output_size) * factor_ho
        self.bias_o = np.zeros((1, output_size))
        
        print(f"Rede Neural inicializada com {input_size}-{hidden_size}-{output_size}. Ativação: {activation.upper()}.")


    def _forward(self, X):
        """Propagação para Frente (Forward Pass)"""
        
        # Camada Oculta
        self.z_h = np.dot(X, self.weights_ih) + self.bias_h
        self.a_h = self.activation(self.z_h) # Saída da camada oculta

        # Camada de Saída
        self.z_o = np.dot(self.a_h, self.weights_ho) + self.bias_o
        self.a_o = self.activation(self.z_o) # Saída final da rede (Previsão)
        
        return self.a_o

    def _backward(self, X, y, a_o):
        """Retropropagação e Ajuste de Pesos (Backward Pass)"""
        
        m = X.shape[0] # Número de exemplos
        
        # 1. Erro na Camada de Saída
        # Cálculo do gradiente (delta_o)
        error_o = a_o - y # Derivada do MSE em relação à saída: (a_o - y)
        d_a_o = self.activation_derivative(a_o)
        delta_o = error_o * d_a_o # Sensibilidade ao erro (delta) na camada de saída
        
        # 2. Erro na Camada Oculta
        # Propagação do erro: (delta_o * weights_ho^T)
        error_h = np.dot(delta_o, self.weights_ho.T)
        d_a_h = self.activation_derivative(self.a_h)
        delta_h = error_h * d_a_h # Sensibilidade ao erro (delta) na camada oculta

        # 3. Ajuste de Pesos (Gradiente Descendente)
        
        # Ajuste de pesos da Camada Oculta para Saída (W_ho)
        d_weights_ho = np.dot(self.a_h.T, delta_o) / m
        d_bias_o = np.sum(delta_o, axis=0, keepdims=True) / m
        
        self.weights_ho -= self.learning_rate * d_weights_ho
        self.bias_o -= self.learning_rate * d_bias_o
        
        # Ajuste de pesos da Camada de Entrada para Oculta (W_ih)
        d_weights_ih = np.dot(X.T, delta_h) / m
        d_bias_h = np.sum(delta_h, axis=0, keepdims=True) / m
        
        self.weights_ih -= self.learning_rate * d_weights_ih
        self.bias_h -= self.learning_rate * d_bias_h

    def train(self, X, y, epochs, print_loss_every=1000):
        """Treinamento da Rede Neural"""
        
        losses = []
        for epoch in range(epochs):
            # Forward
            a_o = self._forward(X)
            
            # Cálculo da perda (MSE)
            loss = np.mean(np.square(a_o - y)) # Função de erro quadrático médio (MSE)
            losses.append(loss)
            
            # Backward
            self._backward(X, y, a_o)
            
            if (epoch + 1) % print_loss_every == 0:
                print(f"Época {epoch + 1}/{epochs}, Loss (MSE): {loss:.6f}")
        
        return losses

    def predict(self, X):
        """Realiza a previsão e retorna a saída da camada final."""
        return self._forward(X)

    def evaluate_binary(self, X, y, threshold=0.5):
        """Avalia a precisão para problemas binários (como XOR)."""
        predictions = self.predict(X)
        binary_predictions = (predictions >= threshold).astype(int)
        accuracy = np.mean(np.all(binary_predictions == y, axis=1)) * 100
        
        results = []
        for input_data, target, pred in zip(X, y, predictions):
            results.append({
                'input': input_data.tolist(),
                'target': target.tolist(),
                'prediction_raw': pred.tolist(),
                'prediction_binary': (pred >= threshold).astype(int).tolist()
            })
            
        return accuracy, results
    
    def evaluate_multiclass(self, X, y):
        """Avalia a precisão para problemas multiclasse (como 7-Segmentos, usando BCD)."""
        predictions = self.predict(X)
        
        # BCD (4 bits) -> Conversão para dígito
        def bcd_to_digit(bcd):
            bcd = np.round(np.clip(bcd, 0, 1)).astype(int)
            digit = 0
            for i in range(4):
                digit += bcd[3-i] * (2**i)
            return digit

        correct_count = 0
        results = []
        
        for input_data, target, pred_raw in zip(X, y, predictions):
            # Decodificação do Alvo (BCD -> Dígito)
            target_digit = bcd_to_digit(target)
            
            # Decodificação da Previsão (Saída da rede -> BCD binário -> Dígito)
            # Para BCD, arredondamos a saída da rede para 0 ou 1
            pred_bcd = np.round(pred_raw).astype(int)
            predicted_digit = bcd_to_digit(pred_bcd)

            is_correct = (target_digit == predicted_digit)
            if is_correct:
                correct_count += 1
            
            results.append({
                'input': input_data.tolist(),
                'target_bcd': target.tolist(),
                'target_digit': target_digit,
                'prediction_raw': pred_raw.tolist(),
                'prediction_bcd': pred_bcd.tolist(),
                'predicted_digit': predicted_digit,
                'correct': is_correct
            })
            
        accuracy = (correct_count / len(X)) * 100
        
        return accuracy, results

# Funções de Execução dos Testes

def run_xor_test():
    """Executa o teste do problema XOR."""
    print("\n" + "="*50)
    print("TESTE 1: PROBLEMA XOR (2-2-1)")
    print("="*50)

    # Dados XOR
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([[0], [1], [1], [0]])

    # Inicializa e treina a rede (2-2-1)
    nn_xor = NeuralNetwork(input_size=2, hidden_size=2, output_size=1, activation='sigmoid', learning_rate=0.5)
    nn_xor.train(X_xor, y_xor, epochs=10000, print_loss_every=2000)

    # Avaliação
    accuracy, results = nn_xor.evaluate_binary(X_xor, y_xor)

    print("\n--- Resultados (XOR)")
    print(f"Acurácia Final: {accuracy:.2f}%")
    for res in results:
        target = ''.join(map(str, res['target']))
        pred = ''.join(map(str, res['prediction_binary']))
        print(f"Entrada: {res['input']} | Esperado: {target} | Predito: {pred} | Saída Bruta: {res['prediction_raw'][0]:.4f}")
    
    return results

def get_7_segment_data():
    """Define os dados de entrada e saída (BCD) para o display de 7 segmentos."""
    # Entrada: 7 segmentos (a, b, c, d, e, f, g)
    # Saída: BCD de 4 bits (d3, d2, d1, d0)
    #
    # Dígitos de 0 a 9 e suas entradas de 7 segmentos:
    # Segmentos: a, b, c, d, e, f, g
    X_seg = np.array([
        [1, 1, 1, 1, 1, 1, 0], # 0
        [0, 1, 1, 0, 0, 0, 0], # 1
        [1, 1, 0, 1, 1, 0, 1], # 2
        [1, 1, 1, 1, 0, 0, 1], # 3
        [0, 1, 1, 0, 0, 1, 1], # 4
        [1, 0, 1, 1, 0, 1, 1], # 5
        [1, 0, 1, 1, 1, 1, 1], # 6
        [1, 1, 1, 0, 0, 0, 0], # 7
        [1, 1, 1, 1, 1, 1, 1], # 8
        [1, 1, 1, 1, 0, 1, 1]  # 9
    ])

    # Saída: BCD (d3, d2, d1, d0)
    y_bcd = np.array([
        [0, 0, 0, 0], # 0
        [0, 0, 0, 1], # 1
        [0, 0, 1, 0], # 2
        [0, 0, 1, 1], # 3
        [0, 1, 0, 0], # 4
        [0, 1, 0, 1], # 5
        [0, 1, 1, 0], # 6
        [0, 1, 1, 1], # 7
        [1, 0, 0, 0], # 8
        [1, 0, 0, 1]  # 9
    ])
    return X_seg, y_bcd

def run_7_segment_test(X_seg, y_bcd, epochs=30000, description="Original"):
    """Executa o teste do display de 7 segmentos (7-5-4)."""
    
    print("\n" + "="*50)
    print(f"TESTE 2/3: 7-SEGMENTOS ({description}) (7-5-4)")
    print("="*50)

    # Inicializa e treina a rede (7-5-4)
    # Usando RELU na camada oculta e Sigmoid na saída para experimentação (conforme o requisito)
    # Mas a rede 7-5-4 com Sigmoid em tudo é mais estável para BCD, vamos usar Sigmoid por padrão.
    nn_7seg = NeuralNetwork(input_size=7, hidden_size=5, output_size=4, activation='sigmoid', learning_rate=0.05)
    nn_7seg.train(X_seg, y_bcd, epochs=epochs, print_loss_every=5000)

    # Avaliação
    accuracy, results = nn_7seg.evaluate_multiclass(X_seg, y_bcd)

    print("\n--- Resultados (7-Segmentos)")
    print(f"Acurácia Final: {accuracy:.2f}%")
    for res in results:
        target_bcd = ''.join(map(str, res['target_bcd']))
        pred_bcd = ''.join(map(str, res['prediction_bcd']))
        
        print(f"Entrada (a-g): {res['input']} | Esperado: {res['target_digit']} ({target_bcd}) | Predito: {res['predicted_digit']} ({pred_bcd}) | Acerto: {'Sim' if res['correct'] else 'NÃO'}")
    
    return results

def run_7_segment_noise_test(X_seg, y_bcd, epochs=30000):
    """Executa o teste de robustez com ruído na entrada."""
    print("\n" + "="*50)
    print("TESTE 3: 7-SEGMENTOS COM RUÍDO (ROBUSTEZ)")
    print("="*50)
    
    # 1. Treinar a rede em dados limpos (o modelo da função run_7_segment_test já está treinado)
    # Para garantir que estamos testando o mesmo modelo, vamos treinar novamente ou usar um modelo novo treinado.
    nn_7seg_robust = NeuralNetwork(input_size=7, hidden_size=5, output_size=4, activation='sigmoid', learning_rate=0.05)
    nn_7seg_robust.train(X_seg, y_bcd, epochs=epochs, print_loss_every=5000)
    
    # 2. Geração de Dados de Teste com Ruído
    X_noise = X_seg.copy()
    
    # Adicionar ruído: Mudar aleatoriamente 1 segmento (bit flip) em CADA dígito
    # Isso simula a falha de 1 LED (liga quando deveria estar desligado, ou vice-versa)
    print("\n--- Gerando conjunto de teste com Ruído (1 Bit Flip por Exemplo)")
    for i in range(X_noise.shape[0]):
        # Escolhe um índice aleatório (0 a 6) para o bit flip
        flip_index = np.random.randint(0, 7)
        # Inverte o bit (0 vira 1, 1 vira 0)
        X_noise[i, flip_index] = 1 - X_noise[i, flip_index]
        print(f"Original {i}: {X_seg[i].tolist()} -> Ruído: {X_noise[i].tolist()} (bit {flip_index} invertido)")


    # Avaliação do modelo treinado nos dados limpos, mas usando dados com ruído
    accuracy_noise, results_noise = nn_7seg_robust.evaluate_multiclass(X_noise, y_bcd)

    print("\n--- Resultados (7-Segmentos com Ruído)")
    print(f"Acurácia Final (Ruído): {accuracy_noise:.2f}%")
    
    
    # Detalhar os resultados do teste de ruído
    results_detail = []
    for i, res in enumerate(results_noise):
        target_bcd = ''.join(map(str, res['target_bcd']))
        pred_bcd = ''.join(map(str, res['prediction_bcd']))
        
        results_detail.append({
            'input_original': X_seg[i].tolist(),
            'input_noise': res['input'],
            'target_digit': res['target_digit'],
            'predicted_digit': res['predicted_digit'],
            'correct': res['correct']
        })
        
        print(f"Original: {results_detail[-1]['input_original']} | Ruído: {res['input']} | Esperado: {res['target_digit']} | Predito: {res['predicted_digit']} | Acerto: {'Sim' if res['correct'] else 'NÃO'}")
    
    return results_detail


# Execução Principal
if __name__ == '__main__':
    
    # TESTE 1: XOR
    xor_outputs = run_xor_test()

    # TESTE 2: 7-SEGMENTOS (LIMPO)
    X_seg, y_bcd = get_7_segment_data()
    seg_outputs_clean = run_7_segment_test(X_seg, y_bcd)

    # TESTE 3: 7-SEGMENTOS (RUÍDO)
    seg_outputs_noise = run_7_segment_noise_test(X_seg, y_bcd)
    
    print("\n" + "="*50)
    print("EXECUÇÃO CONCLUÍDA")
    print("="*50)

    # Nota: A acurácia pode variar devido à inicialização aleatória dos pesos. 
    # Múltiplas execuções podem ser necessárias para garantir 100% de acurácia no XOR.
