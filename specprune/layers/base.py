"""base.py

Code shared by SpecCnn1D and SpecCnn2D: hyperparameter checks, default initializers and
regularizers, creation of the spectral weights, bias + activation, and serialization.

Each subclass only defines what depends on the dimension: how kernel_size / strides are
normalized, the output and padded input sizes (build), and the forward pass (call).

Defaults (identical in 1D and 2D)
---------------------------------
    lambda_in  : TruncatedNormal(1, 0.05) + L1(1e-2) if trained, else frozen ones
    lambda_out : TruncatedNormal(0, 0.05) + L1(1e-2) if trained, else frozen zeros
    alpha      : TruncatedNormal(1, 0.05)            if trained, else frozen ones
    phi        : glorot_uniform                      if trained, else frozen ones
"""

from tensorflow.keras import layers, initializers, activations, regularizers

from .fast import refresh_classic

SPECTRAL_WEIGHTS = ("lambda_in", "lambda_out", "alpha")


class SpectralConvBase(layers.Layer):
    """Base class of the spectral convolutions (not used directly)."""

    def __init__(
        self,
        filters                : int,
        kernel_size,
        strides                       = 1,
        padding                : str  = "valid",
        use_bias               : bool = True,
        activation                    = None,
        groups                 : int  = 1,
        trainable_phi          : bool = True,
        trainable_lambda_in    : bool = True,
        trainable_lambda_out   : bool = True,
        trainable_alpha        : bool = True,
        phi_initializer               = "glorot_uniform",
        lambda_in_initializer         = None,
        lambda_out_initializer        = None,
        alpha_initializer             = None,
        bias_initializer              = "zeros",
        phi_regularizer               = None,
        lambda_in_regularizer         = None,
        lambda_out_regularizer        = None,
        alpha_regularizer             = None,
        bias_regularizer              = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # -- Hyperparameter validation ----------------------------------------
        if filters < 1:
            raise ValueError(f"filters must be >= 1, got {filters}")
        kernel_size, strides = self._normalize(kernel_size, strides)
        if padding not in ("valid", "same"):
            raise ValueError(f"padding must be 'valid' or 'same', got '{padding}'")
        sizes = kernel_size if isinstance(kernel_size, tuple) else (kernel_size,)
        if padding == "same" and any(k % 2 == 0 for k in sizes):
            raise ValueError(f"padding='same' requires odd kernel sizes, got {kernel_size}")
        if groups < 1 or filters % groups != 0:
            raise ValueError(f"filters ({filters}) must be divisible by groups ({groups})")

        self.filters              = filters
        self.groups               = groups
        self.kernel_size          = kernel_size
        self.strides              = strides
        self.padding_mode         = padding
        self.use_bias             = use_bias
        self.trainable_phi        = trainable_phi
        self.trainable_lambda_in  = trainable_lambda_in
        self.trainable_lambda_out = trainable_lambda_out
        self.trainable_alpha      = trainable_alpha

        # Activation stored as identifier for get_config serialization
        self._activation_identifier = activation
        self.activation = activations.get(activation)

        # -- Default initializers (trainable-aware) ---------------------------
        if lambda_in_initializer is None:
            lambda_in_initializer = (initializers.TruncatedNormal(mean=1.0, stddev=0.05)
                                     if trainable_lambda_in else initializers.Ones())
        if lambda_out_initializer is None:
            lambda_out_initializer = (initializers.TruncatedNormal(mean=0.0, stddev=0.05)
                                      if trainable_lambda_out else initializers.Zeros())
        if alpha_initializer is None:
            alpha_initializer = (initializers.TruncatedNormal(mean=1.0, stddev=0.05)
                                 if trainable_alpha else initializers.Ones())

        self.phi_initializer        = initializers.get(phi_initializer)
        self.lambda_in_initializer  = initializers.get(lambda_in_initializer)
        self.lambda_out_initializer = initializers.get(lambda_out_initializer)
        self.alpha_initializer      = initializers.get(alpha_initializer)
        self.bias_initializer       = initializers.get(bias_initializer)

        # -- Default regularizers (L1 when trained) ---------------------------
        if lambda_in_regularizer is None and trainable_lambda_in:
            lambda_in_regularizer = regularizers.L1(1e-2)
        if lambda_out_regularizer is None and trainable_lambda_out:
            lambda_out_regularizer = regularizers.L1(1e-2)

        self.phi_regularizer        = regularizers.get(phi_regularizer)
        self.lambda_in_regularizer  = regularizers.get(lambda_in_regularizer)
        self.lambda_out_regularizer = regularizers.get(lambda_out_regularizer)
        self.alpha_regularizer      = regularizers.get(alpha_regularizer)
        self.bias_regularizer       = regularizers.get(bias_regularizer)

    # --------------------------------------------------------------------------
    # Hooks of the subclasses
    # --------------------------------------------------------------------------

    @staticmethod
    def _normalize(kernel_size, strides):
        """Checked (kernel_size, strides), in the form stored by the layer."""
        raise NotImplementedError

    # --------------------------------------------------------------------------
    # build helpers
    # --------------------------------------------------------------------------

    def _channels(self, C_in: int) -> int:
        """Channels seen by each filter (C_in / groups)."""
        if C_in % self.groups != 0:
            raise ValueError(f"input channels ({C_in}) must be divisible by groups ({self.groups})")
        return C_in // self.groups

    def _add(self, name, shape, trainable, initializer, regularizer):
        """Weight trained (with its regularizer) or frozen (without)."""
        if trainable:
            return self.add_weight(name=name, shape=shape, initializer=initializer,
                                   regularizer=regularizer, trainable=True)
        return self.add_weight(name=name, shape=shape, initializer=initializer, trainable=False)

    def _build_weights(self, phi_shape, L: int, O: int, input_shape) -> None:
        """
        Creates phi_weights, lambda_in (F, C, L), lambda_out and alpha (F, C, O) and bias (F,),
        in this order (the order of the weight files), then finishes build().
        """
        F, C = self.filters, self._C
        self.phi_weights = self._add("phi_weights", (F, C) + tuple(phi_shape), self.trainable_phi,
                                     self.phi_initializer if self.trainable_phi else "ones",
                                     self.phi_regularizer)
        self.lambda_in = self._add("lambda_in", (F, C, L), self.trainable_lambda_in,
                                   self.lambda_in_initializer, self.lambda_in_regularizer)
        self.lambda_out = self._add("lambda_out", (F, C, O), self.trainable_lambda_out,
                                    self.lambda_out_initializer, self.lambda_out_regularizer)
        self.alpha = self._add("alpha", (F, C, O), self.trainable_alpha,
                               self.alpha_initializer, self.alpha_regularizer)
        self.bias = (self._add("bias", (F,), True, self.bias_initializer, self.bias_regularizer)
                     if self.use_bias else None)
        refresh_classic(self)  # lambda figés à (1, 0, 1) : convolution classique (fast.py)
        super().build(input_shape)

    def _finish(self, Y):
        """bias + activation."""
        if self.use_bias:
            Y = Y + self.bias
        if self.activation is not None:
            Y = self.activation(Y)
        return Y

    # --------------------------------------------------------------------------
    # Serialization
    # --------------------------------------------------------------------------

    def get_config(self):
        """Returns the layer config for serialization and cloning."""
        base = super().get_config()
        base.update(dict(
            filters                = self.filters,
            kernel_size            = self.kernel_size,
            strides                = self.strides,
            padding                = self.padding_mode,
            use_bias               = self.use_bias,
            activation             = self._activation_identifier,
            groups                 = self.groups,
            trainable_phi          = self.trainable_phi,
            trainable_lambda_in    = self.trainable_lambda_in,
            trainable_lambda_out   = self.trainable_lambda_out,
            trainable_alpha        = self.trainable_alpha,
            phi_initializer        = initializers.serialize(self.phi_initializer),
            lambda_in_initializer  = initializers.serialize(self.lambda_in_initializer),
            lambda_out_initializer = initializers.serialize(self.lambda_out_initializer),
            alpha_initializer      = initializers.serialize(self.alpha_initializer),
            bias_initializer       = initializers.serialize(self.bias_initializer),
            phi_regularizer        = regularizers.serialize(self.phi_regularizer),
            lambda_in_regularizer  = regularizers.serialize(self.lambda_in_regularizer),
            lambda_out_regularizer = regularizers.serialize(self.lambda_out_regularizer),
            alpha_regularizer      = regularizers.serialize(self.alpha_regularizer),
            bias_regularizer       = regularizers.serialize(self.bias_regularizer),
        ))
        return base

    @classmethod
    def from_config(cls, config):
        """Instantiates the layer from its config dict."""
        return cls(**config)
