#!/usr/bin/env bash
# Sweep of the extended experiments (--fma/--loads/--order/--distinct/--chain, src/gather_ext.cc)
# on one core. Builds KERNEL=intrinsic SP and DP binaries in the job, checks their assembly,
# then runs the sweep three times (SP) and once (DP).
# Usage (from the gather-bench root):
#   sbatch -p work -w granrap2  -C hwperf --cpu-freq=Performance --exclusive -t 00:40:00 run_ext_sweep.sh gnr
#   sbatch -p work -w gracesup1 -C hwperf --exclusive -t 00:40:00 run_ext_sweep.sh grace
# Output: ${WORK}/modeling_v2/<arch>/gatherbench_ext/{build,asm_check,sp_run<r>,dp_run1}.txt
#SBATCH --job-name=gb-ext
#SBATCH --output=gb-ext-%x-%j.out
set -uo pipefail
ARCH="${1:?usage: run_ext_sweep.sh <gnr|grace>}"
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
OUT="${WORK}/modeling_v2/${ARCH}/gatherbench_ext"; mkdir -p "${OUT}"
cd "${ROOT}"
case "${ARCH}" in
    gnr)   module load gcc/14.2.0; ISA=avx512; TAGS="GCC";        KMAX=16; KMAX_DP=8; LANE_SP=16; LANE_DP=8 ;;
    grace) module load gnu/12.2.0 >/dev/null 2>&1 || true; ISA=sve;  # no such module on gracesup1: system gcc 13.3 is used
              TAGS="GCC CLANG";  KMAX=4;  KMAX_DP=2; LANE_SP=16; LANE_DP=8 ;;
esac
{ hostname; grep -m1 'model name' /proc/cpuinfo; lscpu | grep -iE 'model name|^CPU\(s\)|L1d';
  echo "perf_event_paranoid $(cat /proc/sys/kernel/perf_event_paranoid)"; } > "${OUT}/node.txt" 2>&1

build() {  # $1 = DATA_TYPE -> ${OUT}/gb_<dt>
    local dt=$1 tag
    for tag in ${TAGS}; do
        [[ ${tag} == CLANG ]] && { module load clang/grace-20.25.04 >/dev/null 2>&1 || continue; }
        if make TAG=${tag} ISA=${ISA} KERNEL=intrinsic DATA_TYPE=${dt} UNROLL=4 >> "${OUT}/build.txt" 2>&1; then
            cp gather-bench-${tag}-${ISA}-intrinsic "${OUT}/gb_${dt}"
            cp build/${tag}-${ISA}-intrinsic/gather_ext.o "${OUT}/gather_ext_${dt}.o"
            echo "${dt}: built with ${tag} ($(${tag,,} --version 2>/dev/null | head -1; [[ ${tag} == GCC ]] && gcc --version | head -1))" >> "${OUT}/build.txt"
            return 0
        fi
        echo "${dt}: build with ${tag} FAILED" >> "${OUT}/build.txt"
    done
    return 1
}
: > "${OUT}/build.txt"
build SP || { cat "${OUT}/build.txt"; exit 1; }
build DP || echo "DP build failed" >> "${OUT}/build.txt"

# Assembly check (asm_loopcheck.py): per kernel, gather/scatter/FMA/dead-load/constant-load/stack
# references inside the hot loop (16 gathers per iteration).
for dt in SP DP; do
    [[ -f "${OUT}/gather_ext_${dt}.o" ]] || continue
    objdump -d --no-show-raw-insn -C "${OUT}/gather_ext_${dt}.o" > "${OUT}/gather_ext_${dt}.dis"
    python3 -I "${ROOT}/asm_loopcheck.py" "${OUT}/gather_ext_${dt}.dis" | sort > "${OUT}/asm_check_${dt}.txt"
done

NS="0 1 2 3 4 6 8 12 16 24 32"
sweep() {  # $1 = binary, $2 = lane-per-line stride
    local b=$1 sl=$2 s n d k
    for s in ${sl} 1; do
        for n in ${NS}; do taskset -c 0 ${b} -s ${s} --fma ${n}   | tail -1 | sed "s/^/s=${s},/"; done
        for n in ${NS}; do taskset -c 0 ${b} -s ${s} --loads ${n} | tail -1 | sed "s/^/s=${s},/"; done
        for o in a b; do taskset -c 0 ${b} -s ${s} --order ${o} | tail -1 | sed "s/^/s=${s},/"; done
        taskset -c 0 ${b} -s ${s} --order b --elems 8192 | tail -1 | sed "s/^/s=${s},E=8192,/"
        for d in 1 2 4 8 16 32 64; do taskset -c 0 ${b} -s ${s} --order c --dist ${d} | tail -1 | sed "s/^/s=${s},/"; done
        taskset -c 0 ${b} -s ${s} --chain | tail -1 | sed "s/^/s=${s},/"
    done
    for k in 1 2 4 8 16; do
        [[ ${k} -le ${KMAX} ]] || continue
        taskset -c 0 ${b} -s 1 --distinct ${k} | tail -1
        taskset -c 0 ${b} -s 1 --distinct ${k} --shuffle | tail -1
    done
}
for r in $(seq 1 ${RUNS:-3}); do
    { taskset -c 0 "${OUT}/gb_SP" -s ${LANE_SP} --chain | head -2; sweep "${OUT}/gb_SP" ${LANE_SP}; } > "${OUT}/sp_run${r}.txt" 2>&1
done
[[ -x "${OUT}/gb_DP" ]] && { taskset -c 0 "${OUT}/gb_DP" -s ${LANE_DP} --chain | head -2; KMAX=${KMAX_DP} sweep "${OUT}/gb_DP" ${LANE_DP}; } > "${OUT}/dp_run1.txt" 2>&1
echo DONE > "${OUT}/DONE"
