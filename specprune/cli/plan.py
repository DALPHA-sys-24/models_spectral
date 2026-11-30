"""
Plan d'une série d'expériences, découpée en tâches indépendantes : à lancer sur un cluster Slurm
(tableaux de tâches, une tâche par GPU) ou sur sa machine (une ou plusieurs tâches à la fois).

Une série est décrite dans un fichier YAML ou JSON (exemple : configs/experiments/serie1.yaml) : datasets,
nombre de graines, recette d'entraînement, prunings (pré, post, méthodes), valeurs de p, et
réglages Slurm. Le plan découpe le travail en quatre étapes, chacune faite de tâches
indépendantes (une ligne de commande par tâche) :

    1 train     une tâche par (dataset, graine)
    2 prepare   une tâche par (dataset, pruning) : crée le dossier du pruning (rapide, sans GPU)
    3 prune     pré-training : une tâche par (dataset, pruning, run) ;
                post-training : une tâche par (dataset, pruning, run, p, répétition)
    4 finish    une tâche par dataset : résumés (summary.csv) et figures (sans GPU)

Avec une section tune: (options de scripts/tune.py, voir configs/experiments/serie1.yaml), deux étapes
viennent avant : tune (une tâche par (dataset, worker), essais d'une même étude Optuna) puis
tune_export (une tâche par dataset : tuned_params.yaml) ; l'étape train reprend alors les valeurs
tunées (--model_tuner) au lieu de celles de la section train pour les options concernées.

Chaque tâche reprend là où elle s'est arrêtée si on la relance (run interrompu repris, lignes de
pruning déjà faites sautées) : relancer une étape ne refait que ce qui manque.

    python scripts/plan.py serie1        # configs/experiments/serie1.yaml -> jobs/serie1/
    bash jobs/<nom>/prefetch.sh          # télécharge les datasets (sur le nœud de connexion)
    sbatch jobs/<nom>/soumission.sh    # cluster : soumet les 4 étapes, chaînées
    bash jobs/<nom>/run_local.sh 2       # machine locale : 2 tâches à la fois sur le GPU

Fichiers écrits dans jobs/<nom>/ : <étape>.tasks (une commande par ligne), run_task.sh (lance
une ou plusieurs tâches d'une étape), slurm_<étape>.sh (tableau de tâches Slurm), soumission.sh,
run_local.sh, prefetch.sh, plan.json (copie de la description) et logs/.
"""
import json
import math
import os
import shlex
import sys

from .. import CONFIGS_DIR, PROJECT_ROOT
from ..tuning.paths import TRANSFERRED, TUNING_DIR
from ..utils.configio import find_config, list_configs, load_config, load_options
from .common import dataset_info, dataset_tag, parser
from ..utils.log import get_logger

log = get_logger(__name__)

STAGES = ["train", "prepare", "prune", "finish"]
TUNE_STAGES = ["tune", "tune_export"]
GPU_STAGES = {"tune", "train", "prune"}
DEFAULT_P = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
DEFAULT_SLURM = {
    "partition": "batch",          # Lyra : file "batch", une RTX 6000 Ada (48 Go) par nœud
    "gpus": 1,
    "cpus_per_task": 8,
    "mem": "32G",
    "time": {"tune": "1-00:00:00", "tune_export": "00:20:00", "train": "1-00:00:00", "prepare": "00:20:00", "prune": "12:00:00", "finish": "00:30:00"},
    "per_gpu": 1,                  # tâches lancées en même temps sur un GPU (petits modèles : 2-4)
    "account": "",
    # Lyra : modules du cluster (TensorFlow 2.15 compris), sans environnement virtuel
    "setup": ["module --force purge",
              "ml releases/2023a",
              "ml tis/2025",
              "ml CUDA/12.1.1",
              "ml Python/3.11.3-GCCcore-12.3.0",
              "ml SciPy-bundle/2023.07-gfbf-2023a",
              "ml TensorFlow/2.15.1-foss-2023a-CUDA-12.1.1",
              "ml matplotlib/3.7.2",
              "ml Seaborn/0.13.2-gfbf-2023a",
              "ml scikit-learn/1.3.1-gfbf-2023a",
              "ml Optuna/3.5.0-foss-2023a",
              "export TF_GPU_ALLOCATOR=cuda_malloc_async",
              "export TF_CPP_MIN_LOG_LEVEL=2"],
}


def parse_args(argv=None):
    p = parser(__doc__, "experiments")
    p.add_argument("plan", help="fichier YAML / JSON de la série, ou un nom de configs/experiments/ "
                                "(ex. serie1)")
    p.add_argument("--jobs_dir", default="jobs", help="où écrire jobs/<nom>/")
    p.add_argument("--python", default="python", help="interpréteur dans les tâches")
    return p.parse_args(argv)


def cli_args(options):
    """{"epochs": 20, "nesterov": false, "p": [0, 0.5]} -> ["--epochs", "20", "--no-nesterov", ...]."""
    out = []
    for key, value in options.items():
        if isinstance(value, bool):
            out.append(f"--{key}" if value else f"--no-{key}")
        elif isinstance(value, dict):
            out += [f"--{key}", json.dumps(value)]
        elif isinstance(value, (list, tuple)):
            out += [f"--{key}"] + [str(v) for v in value]
        elif value is not None:
            out += [f"--{key}", str(value)]
    return out


def command(python, script, *args):
    return " ".join([python, script] + [shlex.quote(str(a)) for a in args])


def stages(plan):
    return (TUNE_STAGES if plan.get("tune") else []) + STAGES


def tune_settings(plan):
    """Section tune: -> (options de tune.py, nombre de workers, clés tunées, dossier, étiquette)."""
    tune = dict(plan["tune"])
    workers = int(tune.pop("n_workers", 1))
    config = tune.pop("config", "default")
    space = tune.get("search_space")
    if space is None:
        path = find_config(config, os.path.join(CONFIGS_DIR, "tune"))
        if not path:
            sys.exit(f"tune.config {config} : introuvable dans configs/tune/")
        space = load_config(path).get("search_space") or {}
    tuning_dir = tune.pop("tuning_dir", plan.get("tuning_dir", TUNING_DIR))
    # même dossier que scripts/tune.py par défaut : un modèle déjà tuné (par une autre série, ou à la
    # main) est repris tel quel, sans nouvelle recherche
    tag = tune.pop("tuning_tag", "")
    opts = {"config": config, **tune, "n_workers": workers, "tuning_dir": tuning_dir, "tuning_tag": tag or None}
    return opts, workers, set(space) | set(TRANSFERRED), tuning_dir, tag


def build_tasks(plan, python):
    """Lignes de commande de chaque étape, et la description des dossiers produits."""
    name = plan["name"]
    n_runs, seed = int(plan.get("n_runs", 5)), int(plan.get("seed", 42))
    out_dir, prune_dir = plan.get("out_dir", "runs"), plan.get("pruning_dir", "runs_pruning")
    p_values = plan.get("p", DEFAULT_P)
    prunings = plan.get("pruning", [{"mode": "pre"}])
    tasks = {s: [] for s in stages(plan)}
    layout = []
    tuned = tune_settings(plan) if plan.get("tune") else None
    for dataset in plan["datasets"]:
        tag = dataset_tag(dataset)
        group = f"{name}_{tag}"
        group_dir = os.path.join(out_dir, group)
        train = {**plan.get("train", {}), **plan.get("per_dataset", {}).get(dataset, {})}
        if tuned:
            opts, workers, keys, tuning_dir, tag = tuned
            # recette de base des essais : celle de train (sauf epochs : durée d'un essai, dans tune:)
            recipe = {k: v for k, v in train.items() if k not in ("epochs", "save_weights", "spectral_every")}
            tune = ["--dataset", dataset] + cli_args({**recipe, **opts})
            for k in range(workers):
                tasks["tune"].append(command(python, "scripts/tune.py", *tune, "--worker", k))
            tasks["tune_export"].append(command(python, "scripts/tune.py", *tune, "--export_only"))
            # valeurs tunées (et le reste de la recette des essais) reprises par --model_tuner
            train = {k: v for k, v in train.items() if k not in keys}
            train.update({"model_tuner": True, "tuning_dir": tuning_dir, "tuning_tag": tag or None})
        base = ["--dataset", dataset, "--n_runs", n_runs, "--seed", seed, "--out_dir", out_dir,
                "--run_name", group] + cli_args(train)
        for k in range(n_runs):
            tasks["train"].append(command(python, "scripts/train.py", *base, "--shard", f"{k}/{n_runs}"))
        run_dirs = [os.path.join(group_dir, f"seed{seed + k}") for k in range(n_runs)]

        pruned = []
        for pr in prunings:
            pr = dict(pr)
            mode, method = pr.get("mode", "pre"), pr.get("method", "element")
            if pr.get("random_baseline"):   # contrôle : dossier et figure à part
                method_key = f"{method}_random"
            else:
                method_key = method
            label = pr.pop("name", f"{mode}_{method_key}")
            folder = f"{group}_{label}"
            opts = {"mode": mode, "method": method, "p": p_values, **{k: v for k, v in pr.items()
                                                                       if k not in ("mode", "method")}}
            tasks["prepare"].append(command(python, "scripts/prune.py", *run_dirs, "--out_dir", prune_dir,
                                            "--name", folder, "--prepare", *cli_args(opts)))
            repeats = int(pr.get("repeats", 1))
            n_pre = n_runs if mode in ("pre", "both") else 0
            n_post = n_runs * len(p_values) * repeats if mode in ("post", "both") else 0
            n = max(n_pre, n_post)  # "both" : les unités post couvrent aussi les runs du pré
            path = os.path.join(prune_dir, folder)
            for k in range(n):
                tasks["prune"].append(command(python, "scripts/prune.py", "--resume", path, "--shard", f"{k}/{n}"))
            pruned.append((path, mode, method_key, label))

        finish = [command(python, "scripts/prune.py", "--resume", path, "--finish") for path, *_ in pruned]
        finish.append(command(python, "scripts/plot.py", "history", *run_dirs, "--formats", "pdf", "png"))
        chance = plan.get("chance", {}).get(dataset) if isinstance(plan.get("chance"), dict) else plan.get("chance")
        chance = chance if chance is not None else dataset_info(dataset).get("chance")
        extra = ["--chance", chance] if chance else []
        for method in sorted({m for _, _, m, _ in pruned}):  # pré et post d'une méthode ensemble
            same = [(path, mode, label) for path, mode, m, label in pruned if m == method]
            labels = [lab for _, mode, _ in same
                      for lab in (["Pre-training", "Post-training"] if mode == "both" else
                                  ["Pre-training" if mode == "pre" else "Post-training"])]
            finish.append(command(python, "scripts/plot.py", "pruning", *[p for p, _, _ in same],
                                  "--labels", *labels, *extra,
                                  "--out", os.path.join(prune_dir, "figures", f"{group}_{method}")))
        tasks["finish"].append(" && ".join(finish))
        layout.append({"dataset": dataset, "runs": group_dir, "pruning": [p for p, *_ in pruned]})
    return tasks, layout


RUN_TASK = """#!/usr/bin/env bash
# Lance la part INDEX d'une étape : les tâches INDEX*PER+1 ... INDEX*PER+PER du fichier
# <étape>.tasks, en même temps (PER > 1 : plusieurs tâches sur le même GPU). Échoue si une échoue.
#   bash run_task.sh <étape> <INDEX> [PER]
set -uo pipefail
here={here}
stage=$1; index=$2; per=${{3:-1}}
cd {root}
mkdir -p "$here/logs"
pids=(); names=()
for i in $(seq 1 "$per"); do
    n=$((index * per + i))
    line=$(sed -n "${{n}}p" "$here/$stage.tasks")
    [ -z "$line" ] && continue
    echo "[$(date '+%F %T')] $stage tâche $n : $line"
    bash -c "$line" > "$here/logs/${{stage}}_$n.log" 2>&1 &
    pids+=($!); names+=("$n")
done
status=0
for j in ${{!pids[@]}}; do
    if wait "${{pids[$j]}}"; then
        echo "[$(date '+%F %T')] SUCCESS : $stage tâche ${{names[$j]}}"
    else
        code=$?; status=1
        echo "[$(date '+%F %T')] FAILED  : $stage tâche ${{names[$j]}} (code $code), journal : $here/logs/${{stage}}_${{names[$j]}}.log"
    fi
done
exit $status
"""

SLURM = """#!/usr/bin/env bash
#SBATCH --job-name={name}_{stage}
#SBATCH --array=0-{last}
#SBATCH --time={time}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
{gpu}{partition}{account}#SBATCH --output={here}/logs/slurm_{stage}_%A_%a.out
#SBATCH --error={here}/logs/slurm_{stage}_%A_%a.err
# Étape {stage} : {n} tâches, {per} par job ({jobs} jobs). Relancer ce script ne refait que ce qui manque.
# Les commandes des tâches sont dans {here}/{stage}.tasks (une par ligne).
{setup}

echo "=========================================="
echo "{name} : étape {stage}, job $SLURM_ARRAY_TASK_ID / {last}"
echo "Date : $(date)   Nœud : $(hostname)"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader 2>/dev/null || echo "Pas de GPU"
echo "=========================================="
bash {here}/run_task.sh {stage} "$SLURM_ARRAY_TASK_ID" {per}
exit_code=$?
echo "Fini : $(date) (code $exit_code)"
exit $exit_code
"""

SUBMIT = """#!/usr/bin/env bash
#SBATCH --job-name={name}_soumission
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
{partition}{account}#SBATCH --output={here}/logs/soumission_%j.out
# Soumet les étapes à Slurm, chacune après la réussite de la précédente (afterok).
#   sbatch soumission.sh             # toutes les étapes (petit job qui soumet les autres)
#   sbatch soumission.sh prune       # à partir de l'étape prune (les précédentes sont faites)
#   bash soumission.sh               # même chose, directement depuis le nœud de connexion
set -euo pipefail
here={here}
from=${{1:-{first}}}
dep=""
started=0
for stage in {stages}; do
    [ "$stage" = "$from" ] && started=1
    [ $started -eq 0 ] && continue
    jid=$(sbatch --parsable $dep "$here/slurm_$stage.sh")
    jid=${{jid%%;*}}     # --parsable donne "id;cluster" sur certains clusters : garder l'id seul
    if ! [[ "$jid" =~ ^[0-9]+$ ]]; then echo "sbatch $stage : réponse inattendue « $jid »" >&2; exit 1; fi
    echo "$stage : job $jid"
    dep="--dependency=afterok:$jid"
done
echo "Suivi : squeue -u ${{USER:-$(whoami)}} ; journaux : $here/logs/"
"""

LOCAL = """#!/usr/bin/env bash
# Toutes les étapes sur cette machine, J tâches à la fois (défaut 1) sur le GPU.
#   bash run_local.sh [J] [étape de départ]
set -euo pipefail
here={here}
jobs=${{1:-1}}
from=${{2:-{first}}}
started=0
for stage in {stages}; do
    [ "$stage" = "$from" ] && started=1
    [ $started -eq 0 ] && continue
    n=$(grep -c . "$here/$stage.tasks" || true)
    echo "== $stage : $n tâche(s), $jobs à la fois"
    seq 0 $((n - 1)) | xargs -P "$jobs" -I{{}} bash "$here/run_task.sh" "$stage" {{}} 1
done
echo "Fini. Journaux : $here/logs/"
"""


def main(argv=None):
    args = parse_args(argv)
    path = find_config(args.plan, os.path.join(CONFIGS_DIR, "experiments"))
    if not path:
        sys.exit(f"{args.plan} : introuvable (ni tel quel, ni dans configs/experiments/ : "
                 f"{list_configs(os.path.join(CONFIGS_DIR, 'experiments'))})")
    plan = load_options(path, (os.path.join(CONFIGS_DIR, "experiments"),))
    for key in ("name", "datasets"):
        if key not in plan:
            sys.exit(f"{path} : clé \"{key}\" manquante (voir configs/experiments/serie1.yaml)")
    slurm = {**DEFAULT_SLURM, **plan.get("slurm", {})}
    slurm["time"] = {**DEFAULT_SLURM["time"], **plan.get("slurm", {}).get("time", {})}
    tasks, layout = build_tasks(plan, args.python)

    here = os.path.abspath(os.path.join(args.jobs_dir, plan["name"]))
    os.makedirs(os.path.join(here, "logs"), exist_ok=True)
    q = shlex.quote

    def write(fname, text, executable=False):
        path = os.path.join(here, fname)
        with open(path, "w", newline="\n") as f:
            f.write(text)
        if executable:
            os.chmod(path, 0o755)

    names = stages(plan)
    for stage in names:
        write(f"{stage}.tasks", "\n".join(tasks[stage]) + "\n")
        per = int(slurm["per_gpu"]) if stage in GPU_STAGES else 1
        n = len(tasks[stage])
        jobs = math.ceil(n / per)
        write(f"slurm_{stage}.sh", SLURM.format(
            name=plan["name"], stage=stage, last=jobs - 1, time=slurm["time"][stage],
            cpus=slurm["cpus_per_task"] if stage in GPU_STAGES else 2,
            mem=slurm["mem"] if stage in GPU_STAGES else "8G",
            gpu=f"#SBATCH --gres=gpu:{slurm['gpus']}\n" if stage in GPU_STAGES else "",
            partition=f"#SBATCH --partition={slurm['partition']}\n" if slurm["partition"] else "",
            account=f"#SBATCH --account={slurm['account']}\n" if slurm["account"] else "",
            here=here, n=n, per=per, jobs=jobs, setup="\n".join(slurm["setup"])), True)
    write("run_task.sh", RUN_TASK.format(here=q(here), root=q(PROJECT_ROOT)), True)
    write("soumission.sh", SUBMIT.format(
        name=plan["name"], here=q(here), stages=" ".join(names), first=names[0],
        partition=f"#SBATCH --partition={slurm['partition']}\n" if slurm["partition"] else "",
        account=f"#SBATCH --account={slurm['account']}\n" if slurm["account"] else ""), True)
    write("run_local.sh", LOCAL.format(here=q(here), stages=" ".join(names), first=names[0]), True)
    fetch = list(slurm["setup"]) + [f"cd {q(PROJECT_ROOT)}"] + [
        f"{args.python} -c {q(f'from specprune.data import load_dataset; load_dataset({d!r})')}"
        for d in plan["datasets"]]
    write("prefetch.sh", "#!/usr/bin/env bash\n# Télécharge les datasets une fois (les nœuds de "
          "calcul n'ont souvent pas internet ; plusieurs tâches ne doivent pas télécharger en même temps).\n"
          "set -eo pipefail\n" + "\n".join(fetch) + "\n", True)
    with open(os.path.join(here, "plan.json"), "w") as f:
        json.dump({**plan, "slurm": slurm, "layout": layout}, f, indent=2, ensure_ascii=False)

    log.info(f"Plan {plan['name']} : {here}")
    for stage in names:
        per = int(slurm["per_gpu"]) if stage in GPU_STAGES else 1
        log.info(f"  {stage:<11} {len(tasks[stage]):>4} tâche(s)"
                 + (f", {math.ceil(len(tasks[stage]) / per)} job(s) GPU" if stage in GPU_STAGES else ""))
    log.info(f"\n1. bash {here}/prefetch.sh            (datasets, une fois)\n"
             f"2. sbatch {here}/soumission.sh      (cluster)\n"
             f"   ou bash {here}/run_local.sh 1      (cette machine)")


if __name__ == "__main__":
    main()
