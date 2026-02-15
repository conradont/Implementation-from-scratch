"""
Implementação do Scaled Dot-Product Attention (Vaswani et al., "Attention Is All You Need").
Utiliza apenas NumPy — sem bibliotecas de Deep Learning de alto nível.
"""

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Aplica softmax ao longo do eixo especificado (por padrão, na última dimensão).
    Para a matriz de scores (Q K^T / sqrt(d_k)), o softmax é aplicado em cada LINHA.
    Usa subtração do máximo para estabilidade numérica.
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    d_k: int | None = None,
) -> np.ndarray:
    """
    Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V

    O softmax é aplicado em cada LINHA da matriz (Q K^T) / sqrt(d_k),
    conforme a nota do enunciado.

    Parâmetros
    ----------
    Q : np.ndarray
        Matriz de Query, shape (seq_len_q, d_k).
    K : np.ndarray
        Matriz de Key, shape (seq_len_kv, d_k). d_k deve coincidir com Q.
    V : np.ndarray
        Matriz de Value, shape (seq_len_kv, d_v).
    d_k : int | None
        Dimensão dos vetores de chave. Se None, usa Q.shape[-1].

    Retorna
    -------
    np.ndarray
        Matriz de saída com shape (seq_len_q, d_v).
    """
    if d_k is None:
        d_k = Q.shape[-1]

    # (Q K^T) / sqrt(d_k)  -> shape (seq_len_q, seq_len_kv)
    scores = (Q @ K.T) / np.sqrt(d_k)

    # Softmax em cada LINHA da matriz de scores
    attention_weights = softmax(scores, axis=-1)

    # (attention_weights) @ V  -> shape (seq_len_q, d_v)
    output = attention_weights @ V

    return output


class ScaledDotProductAttention:
    """
    Classe que encapsula o mecanismo Scaled Dot-Product Attention.
    Útil para manter estado ou integrar em pipelines.
    """

    def __init__(self, d_k: int | None = None):
        self.d_k = d_k

    def __call__(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
    ) -> np.ndarray:
        return scaled_dot_product_attention(Q, K, V, d_k=self.d_k)

    def forward(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
    ) -> np.ndarray:
        """Alias para __call__."""
        return self(Q, K, V)
