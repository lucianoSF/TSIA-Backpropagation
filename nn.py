import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=6, suppress=True)

print("="*80)
print("SISTEMA DE SLIDES INTERATIVOS: UM PASSO DO ALGORITMO POR CLIQUE")
print("="*80)

# 1. INICIALIZAÇÃO DE PARÂMETROS
X = np.array([0.3, 0.5])
Y = np.array([1.0, 0.0])

W1 = np.array([[0.1, 0.2], [0.1, 0.8], [0.5, 0.9]])
B1 = np.array([0.2, 0.4, 0.6])

W2 = np.array([[0.3, 0.4, 0.4], [0.7, 0.4, 0.4], [0.6, 0.5, 0.3]])
B2 = np.array([0.4, 0.3, 0.7])

W3 = np.array([[0.2, 0.5, 0.1], [0.4, 0.3, 0.6]])
B3 = np.array([0.2, 0.5])

W4 = np.array([[0.3, 0.7], [0.5, 0.8]])
B4 = np.array([0.4, 0.6])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(a):
    return a * (1 - a)

learning_rate = 0.9

class ApresentadorAlgoritmo:
    def __init__(self):
        self.rodada = 1
        self.sub_passo = -1  # Inicia no grafo conceitual da rede
        
        global W1, W2, W3, W4, B1, B2, B3, B4
        self.W1, self.W2, self.W3, self.W4 = W1, W2, W3, W4
        self.B1, self.B2, self.B3, self.B4 = B1, B2, B3, B4

        self.z1, self.a1, self.z2, self.a2, self.z3, self.a3, self.z4, self.s = [None]*8
        self.loss = 0
        self.dL_da4 = None
        self.delta4, self.delta3, self.delta2, self.delta1 = [None]*4
        self.dL_dW4, self.dL_dB4, self.dL_dW3, self.dL_dB3 = [None]*4
        self.dL_dW2, self.dL_dB2, self.dL_dW1, self.dL_dB1 = [None]*4

        self.fig, self.ax = plt.subplots(figsize=(12, 9))
        self.fig.canvas.manager.set_window_title("Visualizador Dinâmico de Redes Neurais")
        
        self.fig.canvas.mpl_connect('button_press_event', self.avancar)
        self.fig.canvas.mpl_connect('key_press_event', self.avancar)
        
        self.calcular_forward_atual()
        self.renderizar_tela()
        plt.show()

    def calcular_forward_atual(self):
        self.z1 = np.dot(self.W1, X) + self.B1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.W2, self.a1) + self.B2
        self.a2 = sigmoid(self.z2)
        self.z3 = np.dot(self.W3, self.a2) + self.B3
        self.a3 = sigmoid(self.z3)
        self.z4 = np.dot(self.W4, self.a3) + self.B4
        self.s = sigmoid(self.z4)
        self.loss = 0.5 * np.sum((Y - self.s) ** 2)

    def avancar(self, event):
        if self.sub_passo == -1:
            self.sub_passo = 0
        elif self.sub_passo == 0:
            self.dL_da4 = self.s - Y
            self.delta4 = self.dL_da4 * sigmoid_derivative(self.s)
            self.dL_dW4 = np.outer(self.delta4, self.a3)
            self.dL_dB4 = self.delta4
            self.sub_passo = 1
        elif self.sub_passo == 1:
            self.delta3 = np.dot(self.W4.T, self.delta4) * sigmoid_derivative(self.a3)
            self.dL_dW3 = np.outer(self.delta3, self.a2)
            self.dL_dB3 = self.delta3
            self.sub_passo = 2
        elif self.sub_passo == 2:
            self.delta2 = np.dot(self.W3.T, self.delta3) * sigmoid_derivative(self.a2)
            self.dL_dW2 = np.outer(self.delta2, self.a1)
            self.dL_dB2 = self.delta2
            self.sub_passo = 3
        elif self.sub_passo == 3:
            self.delta1 = np.dot(self.W2.T, self.delta2) * sigmoid_derivative(self.a1)
            self.dL_dW1 = np.outer(self.delta1, X)
            self.dL_dB1 = self.delta1
            self.sub_passo = 4
        elif self.sub_passo == 4:
            self.W4 -= learning_rate * self.dL_dW4
            self.B4 -= learning_rate * self.dL_dB4
            self.W3 -= learning_rate * self.dL_dW3
            self.B3 -= learning_rate * self.dL_dB3
            self.W2 -= learning_rate * self.dL_dW2
            self.B2 -= learning_rate * self.dL_dB2
            self.W1 -= learning_rate * self.dL_dW1
            self.B1 -= learning_rate * self.dL_dB1
            self.rodada += 1
            self.sub_passo = 0
            self.calcular_forward_atual()
        self.renderizar_tela()
    def desenhar_rede_neural(self):
        camadas_x = [0.1, 0.3, 0.5, 0.7, 0.9]
        neuronios_por_camada = [2, 3, 3, 2, 2] # Mapeamento correto das camadas
        camada_ativa_backprop = 5 - self.sub_passo if self.sub_passo > 0 else None

        coordenadas = {}
        for c, num_nodes in enumerate(neuronios_por_camada):
            coordenadas[c] = []
            espacamento = 0.15
            offset = 0.5 - ((num_nodes - 1) * espacamento) / 2
            for n in range(num_nodes):
                coordenadas[c].append((camadas_x[c], offset + n * espacamento))

        for c in range(len(neuronios_por_camada) - 1):
            cor_linha = '#BDC3C7'
            espessura = 1.0
            if self.sub_passo == 0:
                cor_linha = '#5DADE2'
            elif camada_ativa_backprop is not None and c == (camada_ativa_backprop - 1):
                cor_linha = '#E74C3C'
                espessura = 2.0
            for p1 in coordenadas[c]:
                for p2 in coordenadas[c+1]:
                    self.ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=cor_linha, linewidth=espessura, zorder=1)

        nomes_camadas = ["Entrada (X)", "Oculta 1 (c=1)", "Oculta 2 (c=2)", "Oculta 3 (c=3)", "Saída (c=4)"]
        for c, nós in enumerate(coordenadas.values()):
            for n, (x, y) in enumerate(nós):
                cor_no = '#34495E'
                tamanho = 400
                if self.sub_passo == 0:
                    cor_no = '#2980B9'
                elif camada_ativa_backprop is not None:
                    if c == camada_ativa_backprop:
                        cor_no = '#E74C3C'
                        tamanho = 550
                    elif c == (camada_ativa_backprop - 1):
                        cor_no = '#D35400'
                self.ax.scatter(x, y, color=cor_no, s=tamanho, edgecolor='black', zorder=2)
                rotulo = f"$a_{n}^{{({c})}}$" if c > 0 else f"$X_{n}$"
                if c == 4: rotulo = f"$s_{n}$"
                self.ax.text(x, y - 0.05, rotulo, fontsize=9, ha='center', va='top', color='#2C3E50', fontweight='bold')
            self.ax.text(camadas_x[c], 0.78, nomes_camadas[c], fontsize=9, ha='center', fontweight='bold', color='#7F8C8D')

    def renderizar_tela(self):
        self.ax.clear()
        self.fig.patch.set_facecolor('#F8F9F9')
        self.ax.set_facecolor('#FFFFFF')
        self.desenhar_rede_neural()

        if self.sub_passo == -1:
            self.ax.text(0.05, 0.92, "ARQUITETURA COMPLETA DA REDE NEURAL", fontsize=15, fontweight='bold', color='#2C3E50', transform=self.ax.transAxes)
            introducao_txt = (
                "Estrutura de Camadas Mapeadas do Algoritmo:\n"
                "---------------------------------------------------------------------------------\n"
                " • Camada de Entrada: 2 neurônios (Vetor X)\n"
                " • Camada Oculta c=1: 3 neurônios (Matriz W1: 3x2, Bias B1: 3)\n"
                " • Camada Oculta c=2: 3 neurônios (Matriz W2: 3x3, Bias B2: 3)\n"
                " • Camada Oculta c=3: 2 neurônios (Matriz W3: 2x3, Bias B3: 2)\n"
                " • Camada de Saída  c=4: 2 neurônios (Matriz W4: 2x2, Bias B4: 2 -> Saída s)\n\n"
                "Clique em qualquer lugar da tela para iniciar a simulação passo a passo..."
            )
            props_intro = dict(boxstyle='round,pad=1.0', facecolor='#EAEDED', edgecolor='#BDC3C7', alpha=0.9)
            self.ax.text(0.05, 0.15, introducao_txt, fontsize=11, fontfamily='monospace', color='#2C3E50', transform=self.ax.transAxes, verticalalignment='top', bbox=props_intro)
            self.ax.set_xlim(0, 1); self.ax.set_ylim(0, 1); self.ax.axis('off')
            self.fig.canvas.draw()
            return

        self.ax.text(0.05, 0.94, f"RODADA DE ATUALIZAÇÃO #{self.rodada}", fontsize=15, fontweight='bold', color='#117A65', transform=self.ax.transAxes)
        props_box = dict(boxstyle='round,pad=0.8', facecolor='#FFFFFF', edgecolor='#BDC3C7', alpha=0.9)

        if self.sub_passo == 0:
            titulo = "ETAPA: Passagem para Frente (Forward Pass)"
            formula = r"$z^{(c)} = W^{(c)} \cdot a^{(c-1)} + b^{(c)} \quad a^{(c)} = \sigma(z^{(c)})$"
            valores = (f"Estado Inicial / Predições Calculadas:\n---------------------------------------------------------\n"
                       f" Entrada X : {X}\n Saída s   : {self.s} (Esperado Y: {Y})\n Métrica Custo (Loss L): {self.loss:.6f}\n\n"
                       f"Aperte para INICIAR o Backpropagation de trás para frente...")
        else:
            c = 5 - self.sub_passo
            titulo = f"BACKPROPAGATION: Computação Completa da Camada c = {c}"
            if self.sub_passo == 1:
                formula = (r"$\mathbf{PASSO\ 1\ (Externo):}\ \frac{\partial L}{\partial a^{(4)}} = (a^{(4)} - Y)$"
                           "\n\n"
                           r"$\mathbf{PASSO\ 2:}\ \frac{\partial L}{\partial z^{(4)}} = \frac{\partial L}{\partial a^{(4)}} \odot \frac{\partial a^{(4)}}{\partial z^{(4)}}$"
                           "\n\n"
                           r"$\mathbf{PASSO\ 3:}\ \frac{\partial L}{\partial b^{(4)}} = \frac{\partial L}{\partial z^{(4)}}$"
                           "\n\n"
                           r"$\mathbf{PASSO\ 4:}\ \frac{\partial L}{\partial W^{(4)}} = \frac{\partial L}{\partial z^{(4)}} \cdot (a^{(3)})^T$")
                delta_atual, dw_atual, db_atual, valores_adicionais = self.delta4, self.dL_dW4, self.dL_dB4, f" Passo 1 -> dL/da⁴ : {self.dL_da4}\n"
            else:
                formula = (r"$\mathbf{PASSO\ 5:}\ \frac{\partial L}{\partial a^{(" + str(c) + r")}} = (W^{(" + str(c+1) + r")})^T \cdot \frac{\partial L}{\partial z^{(" + str(c+1) + r")}}$"
                           "\n\n"
                           r"$\mathbf{PASSO\ 2:}\ \frac{\partial L}{\partial z^{(" + str(c) + r")}} = \frac{\partial L}{\partial a^{(" + str(c) + r")}} \odot \frac{\partial a^{(" + str(c) + r")}}{\partial z^{(" + str(c) + r")}}$"
                           "\n\n"
                           r"$\mathbf{PASSO\ 3:}\ \frac{\partial L}{\partial b^{(" + str(c) + r")}} = \frac{\partial L}{\partial z^{(" + str(c) + r")}}$"
                           "\n\n"
                           r"$\mathbf{PASSO\ 4:}\ \frac{\partial L}{\partial W^{(" + str(c) + r")}} = \frac{\partial L}{\partial z^{(" + str(c) + r")}} \cdot (a^{(" + str(c-1) + r")})^T$")
                delta_atual, dw_atual, db_atual = (self.delta3, self.dL_dW3, self.dL_dB3) if c==3 else ((self.delta2, self.dL_dW2, self.dL_dB2) if c==2 else (self.delta1, self.dL_dW1, self.dL_dB1))
                valores_adicionais = ""
            ativ_anterior = f"a^{c-1}" if c > 1 else "X"
            valores = (f"Resultados Computados Matricialmente (Camada c = {c}):\n---------------------------------------------------------\n{valores_adicionais}"
                       f" Passo 2 -> dL/dz^{c} : {delta_atual}\n Passo 3 -> dL/db^{c} : {db_atual}\n Passo 4 -> dL/dW^{c} : \n{dw_atual}\n Utiliza transposta de {ativ_anterior}")

        self.ax.text(0.05, 0.20, titulo, fontsize=12, fontweight='bold', color='#2C3E50', transform=self.ax.transAxes)
        self.ax.text(0.28, 0.02, formula, fontsize=20, color='#BA4A00', ha='center', va='center', transform=self.ax.transAxes)
        self.ax.text(0.53, 0.23, valores, fontsize=20, fontfamily='monospace', color='#1C2833', transform=self.ax.transAxes, verticalalignment='top', bbox=props_box)
        self.ax.set_xlim(0, 1); self.ax.set_ylim(0, 1); self.ax.axis('off')
        self.fig.canvas.draw()

ApresentadorAlgoritmo()
