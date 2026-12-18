#!/bin/bash

set -euo pipefail
export LC_ALL=C

SIZES=${SIZES:-"1024 2048 4096 8192"}
PROCS=${PROCS:-"1 2 4 8 16"}
RUNS=${RUNS:-10}
OUT=${OUT:-results.csv}

echo "algorithm,n,processes,run,time_s" > "$OUT"

for n in $SIZES
do
    for p in $PROCS
    do
        if [ "$p" -le 8 ]; then
            flags="--map-by core --bind-to core"
        else
            flags="--use-hwthread-cpus --map-by hwthread --bind-to hwthread"
        fi

        for run in $(seq "$RUNS")
        do
            for alg in rows cols blocks
            do
                result=$(mpirun $flags -np "$p" ./"$alg" "$n")

                elapsed=$(echo "$result" | awk -F: '/^TIME:/{print $2}')

                if [ -z "$elapsed" ]; then
                    echo "ERROR: Failed to get execution time"
                    exit 1
                fi

                echo "$alg,$n,$p,$run,$elapsed" >> "$OUT"

                echo "$alg n=$n p=$p run=$run time=$elapsed"
            done
        done
    done
done