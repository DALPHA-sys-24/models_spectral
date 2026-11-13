"""speccnn1d.py

Keras Layer implementation of SpecCnn1D.
1D spectral convolution with multi-channel support and lambda modulation.

Depends on spectral_conv_op.py for all tensor operations.
"""

import tensorflow as tf

from .base import SpectralConvBase
from .fast import classic_conv_1d
from .spectral_conv_op import (
    compute_conv_dims_1d,
    spectral_conv_1d,
)


class SpecCnn1D(SpectralConvBase):
    """
    Spectral 1D convolution layer with multi-channel support.

    Effective kernel per (filter f, channel c):

        W_eff[f,c,o,k] = alpha[f,c,o] * phi[f,c,k]
                         * (lambda_in[f,c,o*S+k] - lambda_out[f,c,o])

    Forward pass via a single einsum on sliding windows:

        Y[b,o,f] = sum_c sum_k  W_eff[f,c,o,k] * X_pad[b, o*S+k, c]

    Trainable weights
    -----------------
    phi_weights  : (F, C, K)  -- convolution weights
                                 if trainable_phi=False  : frozen at ones
    lambda_in    : (F, C, L)  -- input modulation  (L = L_raw + 2*P)
                                 if trainable_lambda_in=False  : frozen at ones
    lambda_out   : (F, C, O)  -- output modulation
                                 if trainable_lambda_out=False : frozen at zeros
    alpha        : (F, C, O)  -- inter-channel aggregation
                                 if trainable_alpha=False : frozen at ones
    bias         : (F,)       -- bias (if use_bias=True)

    Parameters
    ----------
    filters : int
    kernel_size : int
    strides : int, default 1
    padding : str, "valid" | "same"
        "same" requires an odd kernel_size.
    use_bias : bool, default True
    activation : str or callable, default None
    groups : int, default 1
        As in Keras Conv1D: channels and filters are split into `groups`
        groups, each filter only sees the C/groups channels of its group.
        Weights then use C/groups instead of C. groups=C, filters=C gives
        the depthwise spectral convolution.

    trainable_phi        : bool, default True
    trainable_lambda_in  : bool, default True
    trainable_lambda_out : bool, default True
    trainable_alpha      : bool, default True

    phi_initializer        : default "glorot_uniform"
    lambda_in_initializer  : default TruncatedNormal(1, 0.05) if trainable, else ones
    lambda_out_initializer : default TruncatedNormal(0, 0.05) if trainable, else zeros
    alpha_initializer      : default TruncatedNormal(1, 0.05) if trainable, else ones
    bias_initializer       : default "zeros"

    phi_regularizer        : default None
    lambda_in_regularizer  : default L1(1e-2) if trainable, else None
    lambda_out_regularizer : default L1(1e-2) if trainable, else None
    alpha_regularizer      : default None
    bias_regularizer       : default None

    Defaults are the same as SpecCnn2D (base.py).

    Special cases
    -------------
    trainable_phi=True, lambda_in frozen at 1, lambda_out frozen at 0,
    trainable_alpha=False => standard Conv1D
    + groups=G            => Conv1D(groups=G)
    """

    def __init__(self, filters: int, kernel_size: int, strides: int = 1, padding: str = "valid",
                 **kwargs):
        super().__init__(filters, kernel_size, strides, padding, **kwargs)

    @staticmethod
    def _normalize(kernel_size, strides):
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        if strides < 1:
            raise ValueError(f"strides must be >= 1, got {strides}")
        return kernel_size, strides

    # --------------------------------------------------------------------------
    # build
    # --------------------------------------------------------------------------

    def build(self, input_shape):
        """Creates trainable weights from input_shape (batch, L_raw, C)."""
        L_raw = int(input_shape[1])
        self._C = self._channels(int(input_shape[2]))   # channels seen by each filter
        K, S = self.kernel_size, self.strides

        # -- Padding and dimension computation --------------------------------
        P       = (K - 1) // 2 if self.padding_mode == "same" else 0
        O, L, _ = compute_conv_dims_1d(L_raw, K, S, P)

        # Stored for call() and compute_output_shape()
        self._L_raw = L_raw
        self._L     = L    # padded length
        self._O     = O    # output length
        self._P     = P
        self._S     = S

        # phi (F, C, K), lambda_in (F, C, L), lambda_out / alpha (F, C, O), bias (F,)
        self._build_weights((K,), L, O, input_shape)

    # --------------------------------------------------------------------------
    # call
    # --------------------------------------------------------------------------

    def call(self, X, training=None):
        """Forward pass.

        Parameters
        ----------
        X        : tf.Tensor, (batch, L_raw, C)
        training : bool or None

        Returns
        -------
        Y : tf.Tensor, (batch, O, F)
        """
        if getattr(self, "classic", False):
            Y = classic_conv_1d(X, self.phi_weights, self._S, self._P, self.groups)
        else:
            Y = spectral_conv_1d(
                X           = X,
                phi_weights = self.phi_weights,
                lambda_in   = self.lambda_in,
                lambda_out  = self.lambda_out,
                alpha       = self.alpha,
                stride      = self._S,
                padding     = self._P,
                groups      = self.groups,
            )   # (batch, O, F)
        return self._finish(Y)

    def compute_output_shape(self, input_shape):
        """Returns (batch, O, filters) given input shape (batch, L_raw, C)."""
        return (input_shape[0], self._O, self.filters)


# ------------------------------------------------------------------------------
# Self-test
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    BATCH, L_RAW, C, F, K = 2, 32, 3, 8, 3
    X = tf.random.normal((BATCH, L_RAW, C))

    # valid + relu
    layer = SpecCnn1D(filters=F, kernel_size=K, padding="valid", activation="relu")
    Y = layer(X)
    assert Y.shape == (BATCH, L_RAW - K + 1, F)
    print(f"valid OK — output {tuple(Y.shape)}")

    # same padding
    layer_same = SpecCnn1D(filters=F, kernel_size=K, padding="same")
    Y_same = layer_same(X)
    assert Y_same.shape == (BATCH, L_RAW, F)
    print(f"same  OK — output {tuple(Y_same.shape)}")

    # all frozen
    layer_fr = SpecCnn1D(filters=F, kernel_size=K,
                         trainable_phi=False, trainable_lambda_in=False,
                         trainable_lambda_out=False, trainable_alpha=False,
                         use_bias=False)
    layer_fr(X)
    assert len(layer_fr.trainable_weights) == 0
    print("frozen OK — 0 trainable params")

    # serialization
    cfg = layer.get_config()
    assert SpecCnn1D.from_config(cfg)(X).shape == Y.shape
    print("get_config/from_config OK")