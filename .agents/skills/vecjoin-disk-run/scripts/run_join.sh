#!/usr/bin/env bash
# One disk-tier vector join run: clears the tier, runs the join (no switches, or a preset), records the drives, the tier and memory,
# stops a block that keeps failing, and writes <OUT_DIR>/<TAG>.{out,meta,summary.txt} (+ answer files when asked).
# usage: run_join.sh
# Environment (defaults in brackets):
#   DB, TABLE, CENTS     database file, corpus table, centroid table (prepare_data.sh centroids)       [required]
#   CONFIG, TIER_DIR     engine YAML and its tier directory (make_config.sh; must hold .vecjoin_tier)    [required]
#   PRESET               SIRIUS_VSS_PRESET: empty for none (the code's defaults, the general mode) | fp32-tier
#                        (the reference) | general | general+routes | general+routes+paironce | general+prefix
#                        | general+reader                                                                [empty]
#   PROBE_TABLE          probe table; a different table makes a two-table join                           [TABLE]
#   SHAPE                self | two (two: the same table read as two sides, SIRIUS_VSS_SELF_JOIN_SHARE=0)  [self]
#   K, NPROBES           neighbours per row, clusters probed                                              [10, 32]
#   EPS                  set: a threshold join (eps) instead of top-k; untested at disk-tier scale         [unset]
#   ANSWER               count: pairs and distance sum only | sample: write the whole answer to ANSWER_DIR
#                        and keep its 1% probe-id sample (hash(left_id) % 100 = 0) in OUT_DIR
#                        | all: keep the whole answer as <TAG>_all.parquet (small tables only)           [count]
#   ANSWER_DIR           where the whole answer goes for ANSWER=sample (not the tier drive while it runs) [OUT_DIR]
#   KEEP_ALL             1: keep the whole answer file after sampling                                     [0]
#   ACCOUNTS             1: join/build accounts, memory audit, half-tier times                            [1]
#   EXTRA_ENV            more VAR=value switches for this run (they win over the preset)                 [unset]
#   OUT_DIR, TAG         where results go, run name                                                       [./vj_runs, <preset>_<table>_<time>]
#   MEM_MAX              run inside a cgroup with this memory limit (e.g. 166G) via systemd-run           [unset]
#   MAX_SECONDS          stop the run after this many seconds                                             [43200]
#   RETRY_STOP           stop the run when one engine task (a build MERGE_SORT, say) has been rescheduled
#                        this many times after running out of device memory                              [5]
#   STALL_REPORT_MIN, STALL_STOP_MIN  no progress (watch_engine.py) for this long: note it in the meta;
#                        stop the run                                                                    [20, 40]
#   LOCK_FILE            one GPU job at a time: the run waits for this lock                               [/tmp/vecjoin_gpu.lock]
#   DROP_CACHES          1: drop the page cache before the run (sudo), so table reads come from the drive
#                        when RAM is larger than the table                                                [0]
#   DUCK_MEM, NUMA_NODE, SIRIUS_DIR, LOG_LEVEL as in duck.sh.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SIRIUS_DIR=${SIRIUS_DIR:-$(git -C "$here" rev-parse --show-toplevel)}; export SIRIUS_DIR
: "${DB:?set DB}" "${TABLE:?set TABLE}" "${CENTS:?set CENTS}" "${CONFIG:?set CONFIG}" "${TIER_DIR:?set TIER_DIR}"
PRESET=${PRESET:-}; PROBE_TABLE=${PROBE_TABLE:-$TABLE}; SHAPE=${SHAPE:-self}; K=${K:-10}; NPROBES=${NPROBES:-32}
ANSWER=${ANSWER:-count}; ACCOUNTS=${ACCOUNTS:-1}; MAX_SECONDS=${MAX_SECONDS:-43200}; VEC_COL=${VEC_COL:-vec}
OUT_DIR=${OUT_DIR:-$PWD/vj_runs}; mkdir -p "$OUT_DIR"; OUT_DIR=$(cd "$OUT_DIR" && pwd); ANSWER_DIR=${ANSWER_DIR:-$OUT_DIR}
p_tag=${PRESET:-nopreset}; TAG=${TAG:-${p_tag//+/_}_${TABLE}_$(date +%m%d_%H%M%S)}
case $DB in /*) ;; *) DB=$PWD/$DB;; esac
P=$OUT_DIR/$TAG.out; M=$OUT_DIR/$TAG.meta; EL=$OUT_DIR/${TAG}_engine; SQLF=$OUT_DIR/$TAG.sql
[ -f "$TIER_DIR/.vecjoin_tier" ] || { echo "run_join: $TIER_DIR has no .vecjoin_tier marker (make_config.sh writes it); refusing to clear it" >&2; exit 2; }

# The join statement.
mode="k => $K"; [ -n "${EPS:-}" ] && mode="join_mode => 'threshold', eps => $EPS"
join="sirius_knn_join('$PROBE_TABLE', '$VEC_COL', '$TABLE', '$VEC_COL', probe_source => 'scan', build_source => 'scan', metric => 'l2', $mode, search_mode => 'approx', clustering => 'cs', n_probes => $NPROBES)"
ALL=$ANSWER_DIR/${TAG}_all.parquet; SAMPLE=$OUT_DIR/${TAG}_sample.parquet
{
  echo ".timer on"
  echo "SELECT * FROM pin_table(name => '$CENTS', tier => 'gpu', format => 'duckdb');"
  echo "SELECT * FROM sirius_kmeans_fit('$CENTS', '$VEC_COL', name => 'cs', rows_are_centroids => true);"
  if [ "$ANSWER" = sample ] || [ "$ANSWER" = all ]; then
    echo "COPY (SELECT left_id, right_id, distance FROM $join) TO '$ALL' (FORMAT parquet);"
  else
    echo "SELECT count(*) AS pairs, sum(CASE WHEN left_id = right_id THEN 1 ELSE 0 END) AS self_hits, round(sum(distance), 3) AS dist_sum FROM $join;"
  fi
} > "$SQLF"

# Switches: the preset if any, then accounts and progress lines, then this run's own (individual switches win over the preset).
envs=(SIRIUS_VECTOR_JOIN_PHASE_DEBUG=1)
[ -n "$PRESET" ] && envs+=(SIRIUS_VSS_PRESET="$PRESET")
[ "$ACCOUNTS" = 1 ] && envs+=(SIRIUS_VSS_JOIN_ACCOUNT=1 SIRIUS_VSS_BUILD_ACCOUNT=1 SIRIUS_VSS_MEM_AUDIT=1 SIRIUS_VSS_HALF_TIMES=1)
[ "$SHAPE" = two ] && [ "$PROBE_TABLE" = "$TABLE" ] && envs+=(SIRIUS_VSS_SELF_JOIN_SHARE=0)
for e in ${EXTRA_ENV:-}; do envs+=("$e"); done

# Block devices behind a path, and their sectors read/written so far (/proc/diskstats).
dev_of() { local s; s=$(findmnt -no SOURCE -T "$1" 2>/dev/null | head -1); s=$(basename "$s"); echo "${s:-unknown}"; }
io_of() { awk -v d="$1" '$3==d {print $6, $10}' /proc/diskstats; }
TDEV=$(dev_of "$TIER_DIR"); DDEV=$(dev_of "$DB")
disk_of() { lsblk -no PKNAME "/dev/$1" 2>/dev/null | head -1 | grep . || echo "$1"; }
DISKS=$( (disk_of "$TDEV"; disk_of "$DDEV") | sort -u | tr '\n' ' ')

exec 9> "${LOCK_FILE:-/tmp/vecjoin_gpu.lock}"
echo "run_join $TAG: waiting for the GPU lock ${LOCK_FILE:-/tmp/vecjoin_gpu.lock}"; flock 9
find "$TIER_DIR" -mindepth 1 ! -name .vecjoin_tier -delete
rm -rf "$EL"; mkdir -p "$EL"; rm -f "$P" "$SAMPLE"
dropped=no; [ "${DROP_CACHES:-0}" = 1 ] && sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null && dropped=yes
{
  echo "tag=$TAG"; echo "commit=$(git -C "$SIRIUS_DIR" rev-parse --short=8 HEAD)$(git -C "$SIRIUS_DIR" diff --quiet HEAD -- src || echo -dirty)"
  shape=$SHAPE; [ "$PROBE_TABLE" != "$TABLE" ] && shape=two-table
  echo "preset=${PRESET:-none}"; echo "env=${envs[*]}"; echo "shape=$shape"; echo "table=$TABLE"; echo "probe_table=$PROBE_TABLE"
  echo "k=$K"; echo "nprobes=$NPROBES"; echo "eps=${EPS:-}"; echo "answer=$ANSWER"
  echo "gpu=$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "host=$(uname -m), $(awk '/MemTotal/ {printf "%.0f GiB", $2/1048576}' /proc/meminfo), $(nproc) cpus"
  echo "config=$CONFIG"; grep -E "usage_limit|capacity_bytes|direct_io|downgrade_root_dirs" "$CONFIG" | tr -s ' ' | sed 's/^ /config_line=/'
  echo "mem_max=${MEM_MAX:-}"; echo "tier_dev=$TDEV"; echo "data_dev=$DDEV"; echo "page_cache_dropped=$dropped"
  [ "$TDEV" = "$DDEV" ] && echo "same_device=1 (source and tier on one drive: timings mix both)"
} > "$M"
T0=($(io_of "$TDEV")); D0=($(io_of "$DDEV"))

# Samplers: tier bytes every 15 s, the engine's resident memory every 5 s.
( while sleep 15; do echo "$(date +%s) $(du -sb "$TIER_DIR" 2>/dev/null | cut -f1)"; done ) > "$OUT_DIR/$TAG.tier.log" 9>&- &
S1=$!
# Drive throughput and utilisation every 10 s (sysstat's iostat), for the disks behind the tier and the table.
S3=; command -v iostat > /dev/null && { iostat -dxm -y 10 $DISKS > "$OUT_DIR/$TAG.iostat.log" 9>&- & S3=$!; }
inner=(env HOME="$HOME" PATH="$PATH" SIRIUS_DIR="$SIRIUS_DIR" CONFIG="$CONFIG" LOG_DIR="$EL" LOG_LEVEL="${LOG_LEVEL:-info}"
       DUCK_MEM="${DUCK_MEM:-30GB}" ${NUMA_NODE:+NUMA_NODE=$NUMA_NODE} "${envs[@]}" "$here/duck.sh" "$DB")
run_cmd=("${inner[@]}")
if [ -n "${MEM_MAX:-}" ]; then
  if sudo -n true 2>/dev/null; then
    run_cmd=(sudo -n systemd-run --scope --quiet --uid="$(id -u)" --gid="$(id -g)" -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 -- "${inner[@]}")
  else
    run_cmd=(systemd-run --user --scope --quiet -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 -- "${inner[@]}")
  fi
fi
S0=$(date +%s)
timeout "$MAX_SECONDS" "${run_cmd[@]}" < "$SQLF" > "$P" 2>&1 9>&- &
RUN=$!
# The engine process (the CLI under pixi), for memory sampling and the watchdog.
engine_pid() { local p; for p in $(pgrep -x duckdb); do grep -qF -- "$SIRIUS_DIR" "/proc/$p/cmdline" 2>/dev/null && { echo "$p"; return; }; done; }
( while sleep 5; do p=$(engine_pid); [ -n "$p" ] && echo "$(date +%s) $(awk '/VmRSS/ {print $2}' /proc/$p/status 2>/dev/null)"; done ) > "$OUT_DIR/$TAG.rss.log" 9>&- &
S2=$!
# Watchdogs, each stops the engine (by PID) and records why in the meta: the same probe block failed 3 times in a row;
# one engine task rescheduled RETRY_STOP times after running out of device memory (the engine itself retries up to
# 100 times, the build's MERGE_SORT included); no progress for STALL_STOP_MIN minutes (watch_engine.py).
WS=$OUT_DIR/$TAG.watch.json; rm -f "$WS"; reported=0; i=0
while kill -0 $RUN 2>/dev/null; do
  sleep 10; i=$((i + 1))
  b=$(grep -E "^\[vecjoin-account\] block [0-9]+ " "$P" 2>/dev/null | awk '{b=$3; t=(index($0," threw")>0); if (t && b==pb && pt) r++; else if (t) r=1; else r=0; pb=b; pt=t; if (r>=3) {print b; exit}}')
  if [ -n "$b" ]; then echo "watchdog=block $b failed 3 times in a row; run stopped" >> "$M"; p=$(engine_pid); [ -n "$p" ] && kill "$p"; break; fi
  [ $((i % 3)) = 0 ] || continue
  w=$(RETRY_STOP=${RETRY_STOP:-5} STALL_REPORT_MIN=${STALL_REPORT_MIN:-20} STALL_STOP_MIN=${STALL_STOP_MIN:-40} python3 "$here/watch_engine.py" "$WS" "$EL" "$P" 2>/dev/null)
  case $w in
    report*) [ $reported = 0 ] && { echo "liveness=${w#report } at $(( $(date +%s) - S0 )) s" >> "$M"; echo "run_join $TAG: ${w#report }"; reported=1; };;
    stop*) echo "watchdog=${w#stop }; run stopped at $(( $(date +%s) - S0 )) s" >> "$M"; echo "run_join $TAG: stopped: ${w#stop }"
           p=$(engine_pid); [ -n "$p" ] && kill "$p"; break;;
    *) reported=0;;
  esac
done
wait $RUN; rc=$?
W=$(( $(date +%s) - S0 )); kill $S1 $S2 $S3 2>/dev/null
T1=($(io_of "$TDEV")); D1=($(io_of "$DDEV"))
{
  echo "rc=$rc"; echo "wall_s=$W"; [ $W -ge "$MAX_SECONDS" ] && echo "stopped=MAX_SECONDS $MAX_SECONDS reached"
  [ ${#T0[@]} -eq 2 ] && [ ${#T1[@]} -eq 2 ] && echo "tier_read_gb=$(( (T1[0]-T0[0]) * 512 / 1000000000 ))" && echo "tier_written_gb=$(( (T1[1]-T0[1]) * 512 / 1000000000 ))"
  if [ "$TDEV" = "$DDEV" ]; then echo "data_read_gb=same drive (tier_read_gb counts both)"
  else [ ${#D0[@]} -eq 2 ] && [ ${#D1[@]} -eq 2 ] && echo "data_read_gb=$(( (D1[0]-D0[0]) * 512 / 1000000000 ))"; fi
  awk 'NF==2 && $2>m {m=$2} END {printf "tier_peak_gb=%.1f\n", m/1e9}' "$OUT_DIR/$TAG.tier.log"
  awk 'NF==2 && $2>m {m=$2} END {printf "rss_peak_gb=%.1f\n", m*1024/1e9}' "$OUT_DIR/$TAG.rss.log"
  [ -s "$OUT_DIR/$TAG.iostat.log" ] && awk '$1 == "Device" {for (i = 1; i <= NF; i++) h[$i] = i; next}
    h["%util"] && NF > 3 && $1 != "" {n[$1]++; r[$1] += $h["rMB/s"]; w[$1] += $h["wMB/s"]; u[$1] += $h["%util"]; if ($h["%util"] >= 90) b[$1]++}
    END {for (d in n) printf "drive_%s=read %.0f MB/s, write %.0f MB/s, util %.0f%% (mean over %d samples of 10 s); %.0f%% of samples at >= 90%% util\n",
         d, r[d] / n[d], w[d] / n[d], u[d] / n[d], n[d], 100 * b[d] / n[d]}' "$OUT_DIR/$TAG.iostat.log"
  echo "oom_throws=$(cat "$EL"/*.log 2>/dev/null | grep -c "OOM at operator")"
  echo "oom_by_operator=$(cat "$EL"/*.log 2>/dev/null | grep -oE "OOM at operator [A-Z_]+" | sort | uniq -c | awk '{printf "%s:%s ", $5, $1}')"
} >> "$M"
find "$TIER_DIR" -mindepth 1 ! -name .vecjoin_tier -delete

# The answer: pairs and distance sum from the file, then its 1% probe-id sample, on the CPU.
if { [ "$ANSWER" = sample ] || [ "$ANSWER" = all ]; } && [ -f "$ALL" ]; then
  [ "$ANSWER" = all ] && SAMPLE=$ALL
  SIRIUS_DISABLE=1 "$here/duck.sh" "$DB" > "$OUT_DIR/$TAG.answer.txt" 2>&1 <<SQL
SELECT count(*) AS pairs, sum(CASE WHEN left_id = right_id THEN 1 ELSE 0 END) AS self_hits, round(sum(distance), 3) AS dist_sum FROM '$ALL';
$( [ "$ANSWER" = sample ] && echo "COPY (SELECT * FROM '$ALL' WHERE hash(left_id) % 100 = 0) TO '$SAMPLE' (FORMAT parquet);")
SQL
  cat "$OUT_DIR/$TAG.answer.txt" >> "$P"
  [ "$ANSWER" = all ] || [ "${KEEP_ALL:-0}" = 1 ] || rm -f "$ALL"
fi
command -v zstd > /dev/null && zstd -q --rm "$EL"/*.log 2>/dev/null
python3 "$here/summarize.py" "$P" > "$OUT_DIR/$TAG.summary.txt" 2>&1
cat "$OUT_DIR/$TAG.summary.txt"
grep -qE "^│ *[0-9]+ *│ *[0-9]+ *│ *-?[0-9.]+ *│$" "$P" || { echo "run_join $TAG: no answer line (rc=$rc); see $P"; exit 1; }
exit 0
