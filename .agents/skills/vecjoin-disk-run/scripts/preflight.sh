#!/usr/bin/env bash
# Facts about this machine that decide the build and the config. Changes nothing except a 256 MiB test file in TIER_DIR.
# usage: preflight.sh       Environment: DB (database file) and TIER_DIR (disk tier directory), both optional.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SIRIUS_DIR=${SIRIUS_DIR:-$(git -C "$here" rev-parse --show-toplevel)}
say() { printf '%-22s %s\n' "$1" "$2"; }
say "arch" "$(uname -m), kernel $(uname -r)"
say "cpus / RAM" "$(nproc) cpus, $(awk '/MemTotal/ {printf "%.0f GiB", $2/1048576}' /proc/meminfo)"
cg=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo "n/a"); say "cgroup memory.max" "$cg (this shell's cgroup)"
command -v numactl > /dev/null && say "NUMA" "$(numactl -H | grep -E '^node [0-9]+ size' | tr -s ' ' | tr '\n' ';')"
if command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader | while read -r l; do say "GPU" "$l"; done
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
  case $cc in
    7.5) a=75-real;; 8.0) a=80-real;; 8.6) a=86-real;; 8.9) a=89-real;; 9.0) a=90a-real;;
    10.0) a="100a-real (Blackwell B200/GB200; never built here)";; 10.3) a="103a-real (Blackwell B300/GB300; never built here)";;
    12.0) a="120-real (never built here)";; *) a="unknown: use <major><minor>-real";;
  esac
  say "build with" "CUDAARCHS=$a"
  say "GPU processes" "$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l) running"
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  [ "${drv:-0}" -lt 580 ] && say "WARNING" "driver $drv is older than 580: the CUDA 13 build will not run (cudaErrorCallRequiresNewerDriver); install 580+ and reboot (Ubuntu with NVIDIA's CUDA apt repo: sudo apt-get install cuda-drivers-580)"
else say "GPU" "nvidia-smi not found"; fi
command -v pixi > /dev/null && say "pixi" "$(pixi --version) (need >= 0.78)" || say "pixi" "not found: curl -fsSL https://pixi.sh/install.sh | bash, then open a new shell"
[ -x "$SIRIUS_DIR/.pixi/envs/default/bin/nvcc" ] && say "nvcc (pixi env)" "$("$SIRIUS_DIR/.pixi/envs/default/bin/nvcc" --version | tail -2 | head -1)"
say "ulimit -n" "soft $(ulimit -Sn), hard $(ulimit -Hn) (runs raise soft to hard)"
lsblk -dno NAME,SIZE,ROTA,TRAN,MODEL -e 1,7,11 2>/dev/null | while read -r n sz rota rest; do
  say "disk $n" "$sz, $([ "$rota" = 1 ] && echo rotational || echo solid-state), ${rest:-?}"; done
existing() { local d=$1; while [ ! -e "$d" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d"; }
dev_of() { local s; s=$(findmnt -no SOURCE -T "$(existing "$1")" 2>/dev/null | head -1); echo "${s:-?}"; }
disk_of() { local s; s=$(dev_of "$1"); lsblk -no PKNAME "$s" 2>/dev/null | head -1 | grep . || basename "$s"; }
for v in DB TIER_DIR; do
  p=${!v:-}; [ -n "$p" ] || continue; d=$p; [ -d "$d" ] || d=$(dirname "$p")
  say "$v" "$p"
  say "  filesystem" "$(dev_of "$d") $(findmnt -no FSTYPE -T "$(existing "$d")") on disk $(disk_of "$d"), $(df -h --output=avail "$(existing "$d")" | tail -1 | tr -d ' ') free of $(df -h --output=size "$(existing "$d")" | tail -1 | tr -d ' ')"
  m=$(lsblk -no MODEL "/dev/$(disk_of "$d")" 2>/dev/null | head -1); [ -n "$m" ] && say "  model" "$m"
done
[ -n "${DB:-}" ] && [ -f "$DB" ] && say "DB size" "$(du -h "$DB" | cut -f1)"
if [ -n "${DB:-}" ] && [ -n "${TIER_DIR:-}" ]; then
  [ "$(disk_of "$(dirname "$DB")")" = "$(disk_of "$TIER_DIR")" ] && say "WARNING" "source table and tier on the same disk: timings mix both" || say "drives" "source and tier on different disks"
fi
if [ -n "${TIER_DIR:-}" ]; then
  mkdir -p "$TIER_DIR"; f=$TIER_DIR/.preflight_odirect
  if dd if=/dev/zero of="$f" bs=1M count=256 oflag=direct status=none 2> /dev/null && dd if="$f" of=/dev/null bs=1M iflag=direct status=none 2> /dev/null; then
    say "O_DIRECT" "works in TIER_DIR (keep DIRECT_IO=1)"
  else say "O_DIRECT" "FAILED in TIER_DIR: cuCascade falls back to buffered I/O there"; fi
  rm -f "$f"
fi
