# The configurations of the capacity experiments: the capacity of the
# simulated culture for several networks and stimulus encodings, a noise
# ceiling from repeated stimuli, and a learning curve. Sourced by
# capacity_job.sbatch and submit_capacity.sh.

# Every configuration, in submission order.
CAPACITY_CONFIGS="e470 ei470 e3i470 e470-amp5-15 e470-pair200 e470-pair600 e470-repeats"

# Training-set sizes of the learning curve, besides the full set of e470.
CAPACITY_LEARNING_CURVE="240 480"

# rpl_job settings shared by every configuration.
CAPACITY_RPL_ARGS="--levels 2 3 4 5 CS --cs-degree 8"

# Set CFG_ARGS (fit_job options) and CFG_REPEATS (presentations per stimulus)
# for configuration $1. With SS_SMOKE=1, sizes shrink to a run of minutes.
capacity_config() {
    local sizes="--n-train 960 --n-test 240 --block-size 30"
    local repeat_sizes="--n-train 240 --n-test 120 --block-size 30"
    CFG_REPEATS=1
    if [ "${SS_SMOKE:-0}" = 1 ]; then
        local short="--history-ms 60 --response-ms 60 --warmup-ms 100 --response-edges 0 20 50 60"
        sizes="--n-train 12 --n-test 4 --block-size 2 $short"
        repeat_sizes="--n-train 6 --n-test 4 --block-size 2 $short"
    fi
    local common="--substrate livn --surrogates RidgeStatic MLPStatic"
    case "$1" in
        e470) CFG_ARGS="$common $sizes --system E-470" ;;
        ei470) CFG_ARGS="$common $sizes --system EI-470" ;;
        e3i470) CFG_ARGS="$common $sizes --system E3I-470" ;;
        # Amplitudes spanning the recruitment threshold (5 to 10 uA) and the
        # start of graded recruitment, instead of 5 to 30 uA.
        e470-amp5-15) CFG_ARGS="$common $sizes --system E-470 --amplitude-range 5 15" ;;
        # Electrode 77 with partners 200 and 600 um away (121 is 400 um away).
        e470-pair200) CFG_ARGS="$common $sizes --system E-470 --electrodes 77 125" ;;
        e470-pair600) CFG_ARGS="$common $sizes --system E-470 --electrodes 77 117" ;;
        e470-repeats)
            CFG_ARGS="$common $repeat_sizes --system E-470"
            CFG_REPEATS=10
            [ "${SS_SMOKE:-0}" = 1 ] && CFG_REPEATS=2
            ;;
        *)
            echo "unknown capacity configuration: $1 (known: $CAPACITY_CONFIGS)" >&2
            return 1
            ;;
    esac
    if [ "${SS_SMOKE:-0}" = 1 ]; then
        CAPACITY_RPL_ARGS="--levels 2 CS --cs-degree 2 --n-episodes 2 --iterations-per-episode 5"
        CAPACITY_LEARNING_CURVE="6"
    fi
}
