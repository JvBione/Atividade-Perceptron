# Perceptron — Exercício Prático (UFRPE — Aula 13)

## Descrição

Implementação do algoritmo de aprendizado do **Perceptron** em Python puro,
aplicado ao exercício da aula 13 de Redes Neurais (Prof. Anderson Cavalcanti).

---

## Estrutura do projeto

```
perceptron.py              # Implementação e execução do exercício
resultado_perceptron.txt   # Log completo com todas as atualizações de peso
README.md                  # Este arquivo
```

---

## Como usar

```python
from perceptron import train_perceptron

# Cada exemplo já inclui x0=1 (bias)
X = [[1, x1, x2, ...], ...]
y = [rotulo1, rotulo2, ...]
w_inicial = [0.0, 0.0, 0.0]   # um peso por atributo + bias
alpha = 0.1
n_ciclos = 2

w_final, log = train_perceptron(X, y, w_inicial, alpha, n_ciclos)
```

### Funções disponíveis

| Função | Descrição |
|---|---|
| `step_function(soma)` | Função de ativação degrau: retorna 1 se soma > 0, senão 0 |
| `predict(x, w)` | Calcula a saída do perceptron para um exemplo |
| `update_weights(w, alpha, error, x)` | Aplica a regra de atualização `θj = θj + α·E·xj` |
| `train_perceptron(X, y, w, alpha, n_ciclos)` | Treina por N ciclos e imprime/retorna o log |

---

## Exercício: Base de dados dos alunos

### Codificação
- `Não → 0`, `Sim → 1`
- Atributos: `x0 = 1` (bias), `x1 = Estudou`, `x2 = Fez o trabalho`
- Rótulo: `Passou` (0 = Não, 1 = Sim)

| Aluno | x1 (Estudou) | x2 (Trabalho) | y (Passou) |
|---|---|---|---|
| Joãozinho | 0 | 0 | 0 |
| Huguinho | 0 | 1 | 0 |
| Zezinho | 1 | 0 | 1 |
| Luizinho | 1 | 1 | 1 |

- **Pesos iniciais:** θ0=0, θ1=0, θ2=0
- **Taxa de aprendizado (α):** 0,1
- **Ciclos:** 2

---

## Resultado dos 2 ciclos

### Ciclo 1

**Joãozinho** — x=[1,0,0], y=0  
`s = 0×1+0×0+0×0 = 0 → h=0` ✓ sem atualização

**Huguinho** — x=[1,0,1], y=0  
`s = 0×1+0×0+0×1 = 0 → h=0` ✓ sem atualização

**Zezinho** — x=[1,1,0], y=1  
`s = 0×1+0×1+0×0 = 0 → h=0` ✗ Erro=1  
```
θ0 = 0 + 0.1×1×1 = 0.1
θ1 = 0 + 0.1×1×1 = 0.1
θ2 = 0 + 0.1×1×0 = 0.0
Pesos → [0.1, 0.1, 0.0]
```

**Luizinho** — x=[1,1,1], y=1  
`s = 0.1×1+0.1×1+0×1 = 0.2 → h=1` ✓ sem atualização

---

### Ciclo 2

**Joãozinho** — x=[1,0,0], y=0  
`s = 0.1×1+0.1×0+0×0 = 0.1 → h=1` ✗ Erro=-1  
```
θ0 = 0.1 + 0.1×(-1)×1 = 0.0
θ1 = 0.1 + 0.1×(-1)×0 = 0.1
θ2 = 0.0 + 0.1×(-1)×0 = 0.0
Pesos → [0.0, 0.1, 0.0]
```

**Huguinho** — x=[1,0,1], y=0  
`s = 0×1+0.1×0+0×1 = 0 → h=0` ✓ sem atualização

**Zezinho** — x=[1,1,0], y=1  
`s = 0×1+0.1×1+0×0 = 0.1 → h=1` ✓ sem atualização

**Luizinho** — x=[1,1,1], y=1  
`s = 0×1+0.1×1+0×1 = 0.1 → h=1` ✓ sem atualização

---

### Pesos finais após 2 ciclos

```
θ0 (bias)          = 0.0
θ1 (Estudou)       = 0.1
θ2 (Fez trabalho)  = 0.0
```

**Observação:** após apenas 2 ciclos os pesos ainda estão convergindo.
O modelo aprendeu que `Estudou` é o fator determinante, mas ainda precisa de
mais iterações para separar corretamente todos os exemplos (Huguinho ainda
seria classificado errado com esses pesos se o bias fosse ligeiramente positivo).

---

## Referência

Slides "Aula 13 — Redes Neurais", Prof. Anderson Cavalcanti, UFRPE.
