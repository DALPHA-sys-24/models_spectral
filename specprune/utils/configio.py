"""
Lecture des fichiers de configuration, en YAML (.yaml, .yml) ou en JSON (.json).

    from specprune.configio import load_config
    cfg = load_config("configs/spectral/default.yaml")     # -> dict

YAML est lu avec PyYAML s'il est installé ; sinon (modules de Lyra, par exemple) avec un lecteur
intégré qui couvre ce qu'utilisent les fichiers de configs/ : dictionnaires et listes par
indentation, listes [a, b], nombres, true / false, null, chaînes avec ou sans guillemets,
commentaires (#). Les tests vérifient que les deux lecteurs donnent le même résultat sur tous les
fichiers de configs/. Pour des YAML plus riches (ancres, blocs |, >...), installer PyYAML.
"""
import json
import os
import re
from typing import Any, Dict, List, Tuple

YAML_EXTENSIONS = (".yaml", ".yml")
CONFIG_EXTENSIONS = YAML_EXTENSIONS + (".json",)


def load_config(path: str) -> Any:
    """Contenu d'un fichier .yaml, .yml ou .json."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not path.lower().endswith(YAML_EXTENSIONS):
        return json.loads(text)
    try:
        import yaml
    except ImportError:
        return parse_yaml(text, path)
    return yaml.safe_load(text)


# --- Lecteur YAML intégré (sous-ensemble) ---------------------------------------------------

_INT = re.compile(r"^[-+]?\d+$")
_FLOAT = re.compile(r"^[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?$")


def _strip_comment(line: str) -> str:
    """Retire un commentaire # (hors guillemets)."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _split_items(text: str) -> List[str]:
    """Éléments d'une liste [a, b, "c, d"] (virgules hors guillemets et crochets)."""
    items, depth, quote, start = [], 0, None, 0
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append(text[start:i])
            start = i + 1
    last = text[start:]
    if last.strip() or items:
        items.append(last)
    return [s.strip() for s in items if s.strip()]


def _scalar(text: str) -> Any:
    s = text.strip()
    if s == "" or s in ("~", "null", "Null", "NULL"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        return [_scalar(x) for x in _split_items(s[1:-1])]
    if s.startswith("{") and s.endswith("}"):
        out = {}
        for item in _split_items(s[1:-1]):
            k, _, v = item.partition(":")
            out[_scalar(k)] = _scalar(v)
        return out
    if _INT.match(s):
        return int(s)
    if _FLOAT.match(s) and ("." in s):   # comme PyYAML : 1e-2 sans point reste une chaîne
        return float(s)
    return s


def _key_value(content: str) -> Tuple[str, str]:
    """'clé: valeur' -> (clé, valeur) ; la clé peut être entre guillemets."""
    if content[0] in "\"'":
        end = content.index(content[0], 1)
        key, rest = content[1:end], content[end + 1:]
        if not rest.lstrip().startswith(":"):
            raise ValueError
        return key, rest.lstrip()[1:].strip()
    m = re.match(r"^([^:]+?):(\s+|$)(.*)$", content)
    if not m:
        raise ValueError
    return _scalar(m.group(1)), m.group(3).strip()


def parse_yaml(text: str, source: str = "<yaml>") -> Any:
    lines = []
    for n, raw in enumerate(text.splitlines(), 1):
        if raw.strip() in ("---", "...") and not lines:
            continue
        if "\t" in raw[:len(raw) - len(raw.lstrip())]:
            raise ValueError(f"{source}:{n} : tabulation dans l'indentation")
        line = _strip_comment(raw)
        if line.strip():
            lines.append((len(line) - len(line.lstrip()), line.strip(), n))
    if not lines:
        return None
    value, i = _block(lines, 0, lines[0][0], source)
    if i != len(lines):
        raise ValueError(f"{source}:{lines[i][2]} : indentation inattendue")
    return value


def _block(lines, i, indent, source):
    """Bloc (dictionnaire ou liste) commençant à la ligne i, d'indentation indent."""
    if lines[i][1].startswith("- ") or lines[i][1] == "-":
        out = []
        while i < len(lines) and lines[i][0] == indent and (lines[i][1].startswith("- ") or lines[i][1] == "-"):
            rest = lines[i][1][1:].strip()
            if not rest:                                   # élément sur les lignes suivantes
                value, i = _block(lines, i + 1, lines[i + 1][0], source)
            elif re.match(r"^[^\"'\[{][^:]*:(\s|$)", rest) or re.match(r"^[\"'][^\"']*[\"']\s*:", rest):
                # "- clé: valeur" : dictionnaire dont la première clé est sur la ligne du tiret
                sub = [(indent + 2, rest, lines[i][2])]
                j = i + 1
                while j < len(lines) and lines[j][0] > indent:
                    sub.append(lines[j])
                    j += 1
                value, k = _block(sub, 0, indent + 2, source)
                if k != len(sub):
                    raise ValueError(f"{source}:{sub[k][2]} : indentation inattendue")
                i = j
            else:
                value, i = _scalar(rest), i + 1
            out.append(value)
        return out, i
    out = {}
    while i < len(lines) and lines[i][0] == indent:
        ind, content, n = lines[i]
        if content.startswith("- "):
            raise ValueError(f"{source}:{n} : élément de liste au milieu d'un dictionnaire")
        try:
            key, rest = _key_value(content)
        except ValueError:
            raise ValueError(f"{source}:{n} : « clé: valeur » attendu, reçu « {content} »") from None
        i += 1
        if rest:
            out[key] = _scalar(rest)
        elif i < len(lines) and (lines[i][0] > indent or
                                 (lines[i][0] == indent and lines[i][1].startswith("- "))):
            out[key], i = _block(lines, i, lines[i][0], source)
        else:
            out[key] = None
    if i < len(lines) and lines[i][0] > indent:
        raise ValueError(f"{source}:{lines[i][2]} : indentation inattendue")
    return out, i


def find_config(name: str, folder: str) -> str:
    """
    Fichier de configuration : `name` tel quel s'il existe, sinon dans `folder`, avec ou sans
    extension (.yaml, .yml, .json). Renvoie "" si rien n'est trouvé.
    """
    if os.path.exists(name):
        return name
    base = os.path.basename(name)
    stem, ext = os.path.splitext(base)
    candidates = [base] if ext.lower() in CONFIG_EXTENSIONS else []
    candidates += [stem + e for e in CONFIG_EXTENSIONS]
    for c in candidates:
        path = os.path.join(folder, c)
        if os.path.exists(path):
            return path
    return ""


def list_configs(folder: str) -> List[str]:
    """Noms (sans extension) des configurations d'un dossier."""
    if not os.path.isdir(folder):
        return []
    return sorted({os.path.splitext(f)[0] for f in os.listdir(folder) if f.lower().endswith(CONFIG_EXTENSIONS)})


def dump_json(obj: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def merge(base: Dict, over: Dict) -> Dict:
    """over par-dessus base ; les dictionnaires imbriqués sont fusionnés clé par clé."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_options(path: str, folders: Tuple[str, ...] = (), _seen: Tuple[str, ...] = ()) -> Any:
    """
    Fichier d'options, avec héritage : « defaults: [base, autre] » (ou « defaults: base ») reprend
    d'abord ces fichiers, dans l'ordre, cherchés à côté du fichier puis dans `folders` ; les clés du
    fichier l'emportent. Les dictionnaires imbriqués (slurm: d'un plan...) sont fusionnés.
    """
    values = load_config(path)
    if not isinstance(values, dict) or "defaults" not in values:
        return values
    parents = values.pop("defaults")
    parents = [parents] if isinstance(parents, str) else list(parents or [])
    seen = _seen + (os.path.abspath(path),)
    out: Dict = {}
    for name in parents:
        found = ""
        for folder in (os.path.dirname(os.path.abspath(path)),) + tuple(folders):
            found = find_config(os.path.join(folder, str(name)), folder) if not os.path.isabs(str(name)) else str(name)
            if found:
                break
        if not found:
            raise ValueError(f"defaults: {name} introuvable (à côté de {path} ou dans {', '.join(folders)})")
        if os.path.abspath(found) in seen:
            raise ValueError(f"defaults: {name} hérite de lui-même ({path})")
        out = merge(out, load_options(found, folders, seen))
    return merge(out, values)
