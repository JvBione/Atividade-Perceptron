"""
Implementação do Perceptron - Aprendizado Supervisionado
UFRPE - Prof. Anderson Cavalcanti
"""


def step_function(soma: float) -> int:
    """Função de ativação degrau (hard limiter): retorna 1 se soma > 0, senão 0."""
    return 1 if soma > 0 else 0


def predict(x: list, w: list) -> int:
    """
    Calcula a saída do perceptron para um exemplo.

    Parâmetros:
        x: vetor de atributos do exemplo (incluindo x0=1 para o bias)
        w: vetor de pesos (incluindo w0 para o bias)

    Retorna:
        Saída prevista (0 ou 1)
    """
    soma = sum(w[i] * x[i] for i in range(len(w)))
    return step_function(soma)


def update_weights(w: list, alpha: float, error: float, x: list) -> list:
    """
    Atualiza os pesos conforme a regra do Perceptron:
        w_j = w_j + alpha * E * x_j

    Parâmetros:
        w:     vetor de pesos atual
        alpha: taxa de aprendizado
        error: erro calculado (y_real - y_previsto)
        x:     vetor de atributos do exemplo

    Retorna:
        Novo vetor de pesos
    """
    return [w[j] + alpha * error * x[j] for j in range(len(w))]


def train_perceptron(
    X: list,
    y: list,
    w_inicial: list,
    alpha: float,
    n_ciclos: int,
    nomes: list = None,
) -> tuple:
    """
    Treina o Perceptron por n_ciclos iterações, imprimindo e registrando
    todos os detalhes de atualização de pesos.

    Parâmetros:
        X:         lista de exemplos, cada um já incluindo x0=1
        y:         lista de rótulos (saídas esperadas)
        w_inicial: vetor de pesos iniciais
        alpha:     taxa de aprendizado
        n_ciclos:  número de ciclos de treinamento
        nomes:     nomes dos exemplos (opcional, para exibição)

    Retorna:
        (w_final, log) — pesos finais e string com todo o log
    """
    w = w_inicial[:]
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    log("=" * 60)
    log("  TREINAMENTO DO PERCEPTRON")
    log("=" * 60)
    log(f"Pesos iniciais : {fmt_w(w)}")
    log(f"Taxa de aprendizado (α) = {alpha}")
    log(f"Número de ciclos: {n_ciclos}")

    for ciclo in range(1, n_ciclos + 1):
        log("")
        log(f"{'─'*60}")
        log(f"  CICLO {ciclo}")
        log(f"{'─'*60}")

        for i, (xi, yi) in enumerate(zip(X, y)):
            nome = nomes[i] if nomes else f"Exemplo {i+1}"
            soma = sum(w[j] * xi[j] for j in range(len(w)))
            h = step_function(soma)
            erro = yi - h

            log("")
            log(f"  Entrada {i+1} ({nome}):")
            log(f"    x = {xi}  |  y_real = {yi}")

            soma_str = " + ".join(
                f"{w[j]:.4g}×{xi[j]}" for j in range(len(w))
            )
            log(f"    s_out = h({soma_str}) = h({soma:.4g}) = {h}")

            if erro == 0:
                log(f"    h(x) = y  ✓  Sem atualização de pesos.")
            else:
                log(f"    h(x) ≠ y  ✗  Erro = {yi} - {h} = {erro}")
                w_novo = update_weights(w, alpha, erro, xi)
                for j in range(len(w)):
                    log(
                        f"    θ{j} = {w[j]:.4g} + {alpha}×({erro})×{xi[j]}"
                        f" = {w_novo[j]:.4g}"
                    )
                w = w_novo
                log(f"    Pesos atualizados: {fmt_w(w)}")

    log("")
    log("=" * 60)
    log(f"  PESOS FINAIS: {fmt_w(w)}")
    log("=" * 60)

    return w, "\n".join(log_lines)


def fmt_w(w: list) -> str:
    return "[" + ", ".join(f"{v:.4g}" for v in w) + "]"


# ─────────────────────────────────────────────
# Exercício prático da aula
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Codificação: Não=0, Sim=1
    # Atributos: [x0=bias, x1=Estudou, x2=FezTrabalho]
    X = [
        [1, 0, 0],  # Joãozinho
        [1, 0, 1],  # Huguinho
        [1, 1, 0],  # Zezinho
        [1, 1, 1],  # Luizinho
    ]
    y = [0, 0, 1, 1]  # Passou: Não=0, Sim=1
    nomes = ["Joãozinho", "Huguinho", "Zezinho", "Luizinho"]

    w_inicial = [0.0, 0.0, 0.0]
    alpha = 0.1
    n_ciclos = 2

    w_final, log_text = train_perceptron(
        X, y, w_inicial, alpha, n_ciclos, nomes
    )

    # Salva o log em arquivo
    with open("/home/claude/resultado_perceptron.txt", "w", encoding="utf-8") as f:
        f.write(log_text)

    print("\nLog salvo em resultado_perceptron.txt")
