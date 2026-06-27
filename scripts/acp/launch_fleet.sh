#!/usr/bin/env bash
# Launch all auxiliary FOAR experiments as parallel 1-GPU H100 jobs (neutral names).
set -u
export PATH="$HOME/.sco/bin:$PATH"
REPO=/mnt/home/huangrunzhong/code/PKU/FGC-project
IMG='registry.cn-sh-01.sensecore.cn/galbot-ccr/vgm-policy:app-20260608181351'
MNT='019908a8-2511-7900-aec9-07b367da1fa1:/mnt/home,0198a752-a7c7-7b85-883f-592d22b03062:/mnt/project'
submit(){ # jobname  "args to train_job.sh"
  sco acp jobs create \
    --workspace-name=galbot-vgm-policy \
    --aec2-name=galbot-h100-ib-cluster-02 \
    --job-name="$1" \
    --training-framework=pt \
    --worker-nodes=1 \
    --worker-spec=N6lS.Iu.I10.1 \
    --quota-type=reserved \
    --container-image-url="$IMG" \
    --storage-mount="$MNT" \
    --command="bash $REPO/scripts/acp/train_job.sh $2" 2>&1 | tail -1
}
submit world-policy-train-f5 "foar_d5 configs/foar_d5.yaml 400"
submit world-policy-train-x5 "flat_d5 configs/flat_d5.yaml 400"
submit world-policy-train-af "foar_full      configs/ablations/foar_full.yaml      300"
submit world-policy-train-ag "foar_noglobal  configs/ablations/foar_noglobal.yaml  300"
submit world-policy-train-au "foar_noguide   configs/ablations/foar_noguide.yaml   300"
submit world-policy-train-an "foar_neighbors configs/ablations/foar_neighbors.yaml 300"
submit world-policy-train-as "foar_noshare   configs/ablations/foar_noshare.yaml   300"
submit world-policy-train-al "foar_local     configs/ablations/foar_local.yaml     300"
