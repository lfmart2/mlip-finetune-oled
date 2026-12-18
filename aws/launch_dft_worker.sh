#!/usr/bin/env bash
# Launch one free-plan DFT worker on AWS EC2 (DECISIONS_LOG row 9). Run on the laptop (WSL):
#     bash aws/launch_dft_worker.sh dft-worker-1
# Needs the AWS CLI profile "mlip". Every resource is tagged project=mlip-finetune-oled.
# Safe to re-run: the key pair and security group are reused if they already exist.
set -euo pipefail

NAME="${1:-dft-worker-1}"
TYPE="m7i-flex.large"                       # 2 vCPU, 8 GiB, free-plan eligible
aw() { aws --profile mlip --region us-east-2 "$@"; }
TAG="Key=project,Value=mlip-finetune-oled"

# 1. Refuse to launch a type the free plan does not allow (the launch would fail anyway).
aw ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true \
    --query "InstanceTypes[].InstanceType" --output text | tr '\t' '\n' | grep -qx "$TYPE" \
    || { echo "$TYPE is not free-plan eligible"; exit 1; }

# 2. SSH key pair; the private key is written once to ~/.ssh and never leaves the laptop.
KEY=~/.ssh/dft-worker.pem
mkdir -p ~/.ssh && chmod 700 ~/.ssh
if ! aw ec2 describe-key-pairs --key-names dft-worker >/dev/null 2>&1; then
    aw ec2 create-key-pair --key-name dft-worker --key-type ed25519 \
        --tag-specifications "ResourceType=key-pair,Tags=[{$TAG}]" \
        --query KeyMaterial --output text > "$KEY"
    chmod 600 "$KEY"
fi

# 3. Firewall (security group): SSH (port 22) from this laptop's current public IP only.
VPC=$(aw ec2 describe-vpcs --filters Name=is-default,Values=true --query "Vpcs[0].VpcId" --output text)
SG=$(aw ec2 describe-security-groups --filters Name=group-name,Values=dft-worker-ssh Name=vpc-id,Values="$VPC" \
     --query "SecurityGroups[0].GroupId" --output text)
if [ "$SG" = "None" ]; then
    SG=$(aw ec2 create-security-group --group-name dft-worker-ssh --description "SSH from the laptop IP only" \
         --vpc-id "$VPC" --tag-specifications "ResourceType=security-group,Tags=[{$TAG}]" \
         --query GroupId --output text)
fi
MYIP=$(curl -s https://checkip.amazonaws.com)
aw ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32" \
    >/dev/null 2>&1 || true                 # already allowed -> AWS says duplicate; ignore

# 4. Current Ubuntu 24.04 LTS image (x86_64), published by Canonical through SSM.
AMI=$(aw ssm get-parameters --names /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
      --query "Parameters[0].Value" --output text)

# 5. Launch: 30 GB disk deleted with the instance; "shutdown" inside the instance = stop (not terminate).
#    No IAM role is attached, so the instance itself has no AWS permissions.
IID=$(aw ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name dft-worker \
      --security-group-ids "$SG" --instance-initiated-shutdown-behavior stop \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":30,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{$TAG}]" "ResourceType=volume,Tags=[{$TAG}]" \
      --query "Instances[0].InstanceId" --output text)
aw ec2 wait instance-running --instance-ids "$IID"

# 6. Guardrail: stop the instance after 1 h with average CPU below 5% (12 x 5-min periods).
aw cloudwatch put-metric-alarm --alarm-name "$NAME-idle-stop" --namespace AWS/EC2 \
    --metric-name CPUUtilization --dimensions Name=InstanceId,Value="$IID" --statistic Average \
    --period 300 --evaluation-periods 12 --threshold 5 --comparison-operator LessThanThreshold \
    --alarm-actions arn:aws:automate:us-east-2:ec2:stop

IP=$(aw ec2 describe-instances --instance-ids "$IID" \
     --query "Reservations[0].Instances[0].PublicIpAddress" --output text)
echo "IID=$IID" >  ~/."$NAME".env
echo "IP=$IP"   >> ~/."$NAME".env
echo "Launched $NAME: $IID at $IP (saved in ~/.$NAME.env)"
echo "Connect:  ssh -i $KEY ubuntu@$IP"
