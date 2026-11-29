"""Noms de dossiers dérivés des options (sans TensorFlow)."""


def dataset_tag(name: str) -> str:
    """Nom de dataset utilisable dans un nom de dossier (tfds:x/y -> x_y, ucr:Nom -> ucr_Nom)."""
    return name.replace("tfds:", "").replace(":", "_").replace("/", "_")
