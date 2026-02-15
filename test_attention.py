"""
Script de teste para validar a implementação do Scaled Dot-Product Attention.
Usa um exemplo numérico simples e verifica forma, propriedades e valor esperado.
"""

import numpy as np
from attention import scaled_dot_product_attention, softmax


def _format_matrix_table(
    arr: np.ndarray,
    title: str,
    col_labels: list[str] | None = None,
) -> str:
    """Formata uma matriz como tabela com bordas e números alinhados."""
    rows, cols = arr.shape
    cell_width = 12
    if col_labels is None:
        col_labels = [f"Col {j}" for j in range(cols)]
    lines = [
        f"  {title}",
        "  ┌" + "┬".join(["─" * cell_width] * cols) + "┐",
    ]
    header = "  │" + "│".join(
        f" {lab:^{cell_width-2}} " for lab in col_labels[:cols]
    ) + "│"
    lines.append(header)
    lines.append("  ├" + "┼".join(["─" * cell_width] * cols) + "┤")
    for i in range(rows):
        cells = "  │" + "│".join(
            f" {float(arr[i, j]):>{cell_width-2}.6f} " for j in range(cols)
        ) + "│"
        lines.append(cells)
    lines.append("  └" + "┴".join(["─" * cell_width] * cols) + "┘")
    return "\n".join(lines)


def test_softmax_per_row():
    """Verifica que o softmax é aplicado por linha e soma 1 em cada linha."""
    x = np.array([[1.0, 2.0, 3.0], [0.5, 1.0, 1.5]])
    out = softmax(x, axis=-1)
    np.testing.assert_allclose(out.sum(axis=1), np.ones(2), err_msg="Softmax por linha deve somar 1")
    print("OK: softmax aplicado por linha (soma = 1 em cada linha)")


def test_shapes():
    """Verifica que as formas de entrada/saída estão corretas."""
    seq_q, seq_kv, d_k, d_v = 3, 4, 8, 6
    Q = np.random.randn(seq_q, d_k).astype(np.float64)
    K = np.random.randn(seq_kv, d_k).astype(np.float64)
    V = np.random.randn(seq_kv, d_v).astype(np.float64)
    out = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (seq_q, d_v), f"Esperado ({seq_q}, {d_v}), obtido {out.shape}"
    print("OK: formas (seq_len_q, d_v) corretas")


def test_exemplo_numerico_fixo():
    """
    Teste com entradas fixas para resultado reproduzível.
    Exemplo: 2 queries, 3 keys/values, d_k = 2, d_v = 2.
    """
    np.random.seed(42)
    Q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    K = np.array([[1.0, 0.5], [0.5, 1.0], [0.0, 1.0]], dtype=np.float64)
    V = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float64)
    d_k = 2

    out = scaled_dot_product_attention(Q, K, V, d_k=d_k)

    # Verificações numéricas
    assert out.shape == (2, 2)
    # Cada linha de saída é combinação convexa das linhas de V (pesos softmax somam 1)
    assert np.all(np.isfinite(out))
    assert not np.any(np.isnan(out))

    # Valores esperados (calculados manualmente para este Q, K, V)
    # scores = Q @ K.T / sqrt(2)
    # Q[0] @ K.T = [1, 0.5, 0]  -> /sqrt(2) = [0.707, 0.354, 0]
    # Q[1] @ K.T = [0.5, 1, 1]   -> /sqrt(2) = [0.354, 0.707, 0.707]
    scores = (Q @ K.T) / np.sqrt(d_k)
    w0 = softmax(scores[0 : 1], axis=-1)  # shape (1, 3)
    w1 = softmax(scores[1 : 2], axis=-1)
    expected_row0 = (w0 @ V).flatten()
    expected_row1 = (w1 @ V).flatten()
    np.testing.assert_allclose(out[0], expected_row0, rtol=1e-9)
    np.testing.assert_allclose(out[1], expected_row1, rtol=1e-9)

    print("OK: exemplo numérico fixo — saída consistente com softmax por linha e V")
    print()
    print(_format_matrix_table(Q, "Q (Query)  [2×2]", ["d₀", "d₁"]))
    print()
    print(_format_matrix_table(K, "K (Key)    [3×2]", ["d₀", "d₁"]))
    print()
    print(_format_matrix_table(V, "V (Value)  [3×2]", ["d₀", "d₁"]))
    print()
    print(_format_matrix_table(out, "Saída      [2×2]", ["d₀", "d₁"]))


def test_consistencia_classe():
    """Verifica que a classe ScaledDotProductAttention produz o mesmo resultado que a função."""
    from attention import ScaledDotProductAttention

    Q = np.random.randn(4, 8)
    K = np.random.randn(6, 8)
    V = np.random.randn(6, 10)
    out_fn = scaled_dot_product_attention(Q, K, V, d_k=8)
    attn = ScaledDotProductAttention(d_k=8)
    out_cls = attn(Q, K, V)
    np.testing.assert_allclose(out_fn, out_cls, err_msg="Classe e função devem coincidir")
    print("OK: classe e função produzem o mesmo resultado")


if __name__ == "__main__":
    print("=== Testes do Mecanismo de Scaled Dot-Product Attention ===\n")
    test_softmax_per_row()
    test_shapes()
    test_exemplo_numerico_fixo()
    test_consistencia_classe()
    print("\n=== Todos os testes passaram. ===")
