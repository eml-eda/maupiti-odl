#!/usr/bin/env bash
set -euo pipefail

seeds=(42 6 0 2001)
shots=(1 4 16 32 64)
exclude_sets=("3 4" "4" "none")
training_targets=(all last_layer new_neuron)
output_root="experiments/maupiti-odl/baselines"
num_epochs=30
device="auto"
gesture=0
dry_run=0
run_replay=1
run_no_replay=1

usage() {
    cat <<'USAGE'
Usage: scripts/launch_baselines.sh [OPTIONS]

Run replay and no-replay baselines with configurable sweeps.
All sweep options have defaults, so the script can be run without arguments.

Options:
  --seeds "42 6 0 2001"            Space-separated random seeds.
  --shots "1 4 16 32 64"           Space-separated few-shot values.
  --exclude-sets "3 4;4;none"      Semicolon-separated excluded-class sets.
                                    Default: "3 4", "4", and no excluded classes.
                                    Use "none" for no excluded classes.
  --targets "all last_layer"       Space-separated replay training targets.
  --output-root PATH               Base output directory.
  --num-epochs N                   Number of epochs for each run.
  --device auto|cpu|cuda           Device passed to the Python scripts.
  --gesture                        Use the gesture dataset.
  --replay-only                    Run only replay variants.
  --no-replay-only                 Run only no-replay variants.
  --dry-run                        Print commands without executing them.
  -h, --help                       Show this help.
USAGE
}

split_words() {
    local input="$1"
    read -r -a REPLY <<< "$input"
}

split_exclude_sets() {
    local input="$1"
    IFS=';' read -r -a REPLY <<< "$input"
}

exclude_label() {
    local value="$1"
    if [[ -z "$value" || "$value" == "none" ]]; then
        echo "none"
    else
        echo "$value" | tr ' ' '_'
    fi
}

exclude_args() {
    local value="$1"
    if [[ -n "$value" && "$value" != "none" ]]; then
        # shellcheck disable=SC2206
        local classes=($value)
        printf '%s\0' "-e" "${classes[@]}"
    fi
}

run_cmd() {
    printf '+ '
    printf '%q ' "$@"
    printf '\n'
    if [[ "$dry_run" -eq 0 ]]; then
        "$@"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seeds)
            split_words "$2"
            seeds=("${REPLY[@]}")
            shift 2
            ;;
        --shots)
            split_words "$2"
            shots=("${REPLY[@]}")
            shift 2
            ;;
        --exclude-sets)
            split_exclude_sets "$2"
            exclude_sets=("${REPLY[@]}")
            shift 2
            ;;
        --targets)
            split_words "$2"
            training_targets=("${REPLY[@]}")
            shift 2
            ;;
        --output-root)
            output_root="$2"
            shift 2
            ;;
        --num-epochs)
            num_epochs="$2"
            shift 2
            ;;
        --device)
            device="$2"
            shift 2
            ;;
        --gesture)
            gesture=1
            shift
            ;;
        --replay-only)
            run_replay=1
            run_no_replay=0
            shift
            ;;
        --no-replay-only)
            run_replay=0
            run_no_replay=1
            shift
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

common_args=(--num_epochs "$num_epochs" --device "$device")
if [[ "$gesture" -eq 1 ]]; then
    common_args+=(--gesture)
fi

for seed in "${seeds[@]}"; do
    for exclude_set in "${exclude_sets[@]}"; do
        label=$(exclude_label "$exclude_set")
        base_path="$output_root/exclude-$label"

        mapfile -d '' -t exc_args < <(exclude_args "$exclude_set")

        for shot in "${shots[@]}"; do
            for target in "${training_targets[@]}"; do
                if [[ "$run_replay" -eq 1 ]]; then
                    run_cmd env SEED="$seed" python train_replay.py \
                        --path "$base_path/replay" \
                        "${common_args[@]}" \
                        --N_shots "$shot" \
                        --training_target "$target" \
                        --replay \
                        "${exc_args[@]}"
                fi

                if [[ "$run_no_replay" -eq 1 ]]; then
                    run_cmd env SEED="$seed" python train_replay.py \
                        --path "$base_path/no_replay" \
                        "${common_args[@]}" \
                        --N_shots "$shot" \
                        --training_target "$target" \
                        "${exc_args[@]}"
                fi
            done
        done
    done
done
