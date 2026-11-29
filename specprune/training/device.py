"""Appareil de calcul : GPU demandé, croissance mémoire, précision mixte."""
import sys

import tensorflow as tf


def setup_device(device: str, mixed_precision: bool = False):
    """Vérifie que le GPU demandé existe, active la croissance mémoire ; renvoie les GPU visibles."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if device.upper().startswith("/GPU") and not gpus:
        sys.exit(f"Aucun GPU visible par TensorFlow : impossible d'utiliser {device}. "
                 "Vérifiez l'installation, ou passez --device /CPU:0.")
    if mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    return gpus
