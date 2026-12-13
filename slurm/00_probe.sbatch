#!/bin/bash
# Milestone 0, step 1: read-only environment probe for the Almesbar GPU nodes.
# Answers: GPU/driver/CUDA, PCIe link, NUMA, pinned-memory limit, node-local disk,
# Nsight counter permission, containers, outbound internet, and a small O_DIRECT disk test.
#
# Submit (partition name comes from `sinfo -s`; account is the course project):
#   sbatch --partition=<GPU_PARTITION> slurm/00_probe.sbatch
#
#SBATCH --job-name=kv_probe
#SBATCH --account=teach0030
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=probe_%j.out
#SBATCH --error=probe_%j.err

section() { echo; echo "##### $*"; }
run()     { echo "\$ $*"; "$@" 2>&1; echo "[rc=$?]"; }
have()    { command -v "$1" >/dev/null 2>&1; }

section "identity"
run hostname
run date -Is
echo "SLURM_JOB_ID=$SLURM_JOB_ID SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST"
echo "TMPDIR=${TMPDIR:-<unset>} SLURM_TMPDIR=${SLURM_TMPDIR:-<unset>} PWD=$PWD"

section "gpu"
run nvidia-smi
run nvidia-smi --query-gpu=index,name,driver_version,memory.total,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,clocks.max.sm,clocks.max.mem --format=csv
run nvidia-smi topo -m
echo "--- profiling counter permission (RmProfilingAdminOnly=1 means Nsight Compute counters are admin-only)"
grep -i RmProfilingAdminOnly /proc/driver/nvidia/params 2>&1

section "cpu / numa / memory"
run lscpu
run numactl -H
run free -g
echo "--- memlock limit (pinned memory is capped by this; 'unlimited' is what we want)"
ulimit -l
ulimit -a
cat /sys/kernel/mm/transparent_hugepage/enabled 2>&1

section "storage layout"
run df -hT
run lsblk -d -o NAME,ROTA,SIZE,TYPE,MODEL,TRAN
run findmnt -t xfs,ext4,nfs,nfs4,lustre,beegfs,gpfs,tmpfs
for d in /tmp /scratch /local /localscratch /dev/shm /nvme "$TMPDIR" "$SLURM_TMPDIR"; do
  [ -n "$d" ] && [ -d "$d" ] && { echo "--- $d"; ls -ld "$d"; df -hT "$d" | tail -1; }
done

section "toolchain / modules"
for t in nvcc gcc g++ cmake make fio ncu nsys nsys-ui apptainer singularity podman docker uv conda python3 git curl numactl; do
  if have "$t"; then echo "$t: $(command -v $t)"; else echo "$t: -"; fi
done
source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/Modules/init/bash 2>/dev/null
run module avail 2>&1
for pat in cuda nsight nvhpc cudnn apptainer singularity gcc cmake fio miniconda python; do
  echo "--- module spider $pat"; module spider "$pat" 2>&1 | head -25
done

section "outbound internet from the compute node (HTTP status only)"
for u in https://pypi.org https://files.pythonhosted.org https://huggingface.co https://github.com https://download.pytorch.org; do
  echo -n "$u -> "; curl -s -o /dev/null -m 10 -w "%{http_code}\n" -I "$u" 2>&1
done
echo "proxy env: http_proxy=${http_proxy:-} https_proxy=${https_proxy:-}"

section "O_DIRECT sequential disk test (2 GiB) per candidate directory; /dpc is the parallel FS for comparison"
for d in "$TMPDIR" "$SLURM_TMPDIR" /tmp /scratch /local /localscratch "$PWD"; do
  [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] || continue
  f="$d/kvprobe.$$"
  echo "=== $d  ($(df -hT "$d" | tail -1 | awk '{print $2" "$7}'))"
  timeout 180 dd if=/dev/zero of="$f" bs=1M count=2048 oflag=direct 2>&1 | tail -1
  sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null
  timeout 180 dd if="$f" of=/dev/null bs=1M iflag=direct 2>&1 | tail -1
  rm -f "$f"
done

section "python / conda"
run python3 --version
module load miniconda/3 2>&1 | head -3
run python --version
run conda --version

section "done"
date -Is
