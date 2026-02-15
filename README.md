# LAB P1-01: Implementação do Mecanismo de Self-Attention

Implementação do **Scaled Dot-Product Attention** com base no artigo *"Attention Is All You Need"* (Vaswani et al.), utilizando apenas **NumPy** (álgebra linear). Não são utilizadas camadas de redes neurais de alto nível (Keras, `nn.MultiheadAttention`, etc.).

## Fórmula implementada

O aluno deve basear a implementação na fórmula:

**Attention(Q, K, V) = softmax( (Q K^T) / √(d_k) ) V**

- **Q**: matriz de Query  
- **K**: matriz de Key  
- **V**: matriz de Value  
- **d_k**: dimensão dos vetores de chave (escalar usado na normalização)

O **softmax é aplicado em cada linha** da matriz resultante do produto escalar escalonado `(Q K^T) / √(d_k)`.

---

## Estrutura do repositório

```
.
├── attention.py        # Implementação da função e da classe de Attention
├── test_attention.py   # Script de testes com exemplo numérico
├── requirements.txt   # Dependência: NumPy
└── README.md          # Este arquivo
```

---

## Como executar

### 1. Ambiente (opcional)

Recomenda-se um ambiente virtual:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
# source venv/bin/activate
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Rodar os testes

```bash
python test_attention.py
```

Saída esperada: todos os testes passando e impressão da saída do exemplo numérico.

### 4. Usar no código

```python
import numpy as np
from attention import scaled_dot_product_attention

Q = np.random.randn(4, 8)   # 4 sequências, d_k = 8
K = np.random.randn(6, 8)   # 6 keys
V = np.random.randn(6, 10)  # 6 values, d_v = 10

out = scaled_dot_product_attention(Q, K, V, d_k=8)
# out.shape == (4, 10)
```

---

## Aplicação da normalização √(d_k)

O termo **√(d_k)** é o fator de escala no **Scaled Dot-Product Attention**.

- **Produto escalar**: os scores de atenção são `Q K^T`, ou seja, produto escalar entre cada vetor de query e cada vetor de key. Quando `d_k` é grande, esses produtos tendem a ter magnitude grande.
- **Problema**: valores grandes após o produto levam o softmax a ficar muito “pontiagudo” (probabilidades próximas de 0 ou 1), o que reduz o gradiente e dificulta o treinamento.
- **Solução**: dividir os scores por **√(d_k)** antes do softmax. Assim, a variância dos scores fica estável com o crescimento de `d_k`, mantendo o softmax em uma região mais suave e os gradientes mais úteis.

Na implementação, isso é feito na linha:

```python
scores = (Q @ K.T) / np.sqrt(d_k)
```

Ou seja: **a normalização com √(d_k) é aplicada dividindo a matriz de scores (Q K^T) por √(d_k) antes de aplicar o softmax por linha.**

---

## Exemplo de entrada e saída

**Entrada (exemplo usado em `test_attention.py`):**

- **Q** (2×2):  
  `[[1, 0], [0, 1]]`  
- **K** (3×2):  
  `[[1, 0.5], [0.5, 1], [0, 1]]`  
- **V** (3×2):  
  `[[1, 0], [0, 1], [0.5, 0.5]]`  
- **d_k** = 2  

**Passos:**

1. Scores: `(Q K^T) / √2` → matriz 2×3.  
2. Softmax em cada **linha** dessa matriz → matriz de pesos 2×3 (cada linha soma 1).  
3. Saída: pesos × V → matriz 2×2.

**Saída (matriz 2×2):** valores finitos, sem NaN; cada linha é combinação convexa das linhas de V.

**Exemplo de saída ao executar os testes** (`python test_attention.py`):

```
=== Testes do Mecanismo de Scaled Dot-Product Attention ===

OK: softmax aplicado por linha (soma = 1 em cada linha)
OK: formas (seq_len_q, d_v) corretas
OK: exemplo numérico fixo — saída consistente com softmax por linha e V

  Q (Query)  [2×2]
  ┌────────────┬────────────┐
  │     d₀     │     d₁     │
  ├────────────┼────────────┤
  │   1.000000 │   0.000000 │
  │   0.000000 │   1.000000 │
  └────────────┴────────────┘

  K (Key)    [3×2]
  ┌────────────┬────────────┐
  │     d₀     │     d₁     │
  ├────────────┼────────────┤
  │   1.000000 │   0.500000 │
  │   0.500000 │   1.000000 │
  │   0.000000 │   1.000000 │
  └────────────┴────────────┘

  V (Value)  [3×2]
  ┌────────────┬────────────┐
  │     d₀     │     d₁     │
  ├────────────┼────────────┤
  │   1.000000 │   0.000000 │
  │   0.000000 │   1.000000 │
  │   0.500000 │   0.500000 │
  └────────────┴────────────┘

  Saída      [2×2]
  ┌────────────┬────────────┐
  │     d₀     │     d₁     │
  ├────────────┼────────────┤
  │   0.567831 │   0.432169 │
  │   0.444894 │   0.555106 │
  └────────────┴────────────┘
OK: classe e função produzem o mesmo resultado

=== Todos os testes passaram. ===
```

---

## Referência

- Vaswani, A. et al., *"Attention Is All You Need"*, NeurIPS 2017.
