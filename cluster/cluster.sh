#!/usr/bin/env bash
# Manage the Spark cluster. Run on the master node.
#   ./cluster.sh setup    run setup_node.sh on every worker, in parallel
#   ./cluster.sh start    start the Spark master here and a Spark worker on every worker
#   ./cluster.sh status   show the workers the master can see
#   ./cluster.sh stop     stop all Spark processes (the EC2 machines keep running)
#   ./cluster.sh sync     copy ~/6650-Final (code and data/bh, not results) to every worker
# The workers' PRIVATE IPs go in ~/workers.txt, one per line.
set -euo pipefail

NODE_USER="${NODE_USER:-$(id -un)}"  # same login user as on the master
WORKERS_FILE="${WORKERS_FILE:-$HOME/workers.txt}"
WORKER_CORES="${WORKER_CORES:-2}"
WORKER_MEMORY="${WORKER_MEMORY:-6g}"
REPO_URL="${REPO_URL:-https://github.com/TarynDeng/6650-Final.git}"
BRANCH="${BRANCH:-main}"
HERE="$(cd "$(dirname "$0")" && pwd)"

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=10)
if [ -f "$HOME/.ssh/labsuser.pem" ]; then SSH_OPTS+=(-i "$HOME/.ssh/labsuser.pem"); fi

private_ip() {  # this machine's private IP, from the EC2 metadata service
  local token
  token=$(curl -sf -X PUT http://169.254.169.254/latest/api/token \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
  curl -sf -H "X-aws-ec2-metadata-token: $token" \
    http://169.254.169.254/latest/meta-data/local-ipv4
}
MASTER_IP="${MASTER_IP:-$(private_ip)}"
MASTER_URL="spark://$MASTER_IP:7077"
DAEMON='source ~/spark-env.sh && "$SPARK_HOME/sbin/spark-daemon.sh"'

workers() {
  [ -f "$WORKERS_FILE" ] || { echo "missing $WORKERS_FILE (one worker private IP per line)" >&2; exit 1; }
  grep -Eo '^[0-9]+(\.[0-9]+){3}' "$WORKERS_FILE"
}
on() { ssh -n "${SSH_OPTS[@]}" "$NODE_USER@$1" "$2"; }

cmd_setup() {
  mkdir -p "$HOME/setup-logs"
  local ip
  for ip in $(workers); do
    ( scp -q "${SSH_OPTS[@]}" "$HERE/setup_node.sh" "$NODE_USER@$ip:" &&
      on "$ip" "REPO_URL='$REPO_URL' BRANCH='$BRANCH' bash ~/setup_node.sh" ) \
      > "$HOME/setup-logs/$ip.log" 2>&1 &
    echo "setting up $ip  (log: ~/setup-logs/$ip.log)"
  done
  local failed=0 pid
  for pid in $(jobs -p); do wait "$pid" || failed=1; done
  for ip in $(workers); do
    if grep -q '^== done on' "$HOME/setup-logs/$ip.log"; then echo "OK    $ip"; else echo "FAIL  $ip  (see ~/setup-logs/$ip.log)"; fi
  done
  return "$failed"
}

cmd_start() {
  bash -c "$DAEMON start org.apache.spark.deploy.master.Master 1 --host $MASTER_IP --port 7077 --webui-port 8080"
  local ip
  for ip in $(workers); do
    on "$ip" "$DAEMON start org.apache.spark.deploy.worker.Worker 1 --host $ip --webui-port 8081 --cores $WORKER_CORES --memory $WORKER_MEMORY $MASTER_URL"
  done
  echo "waiting 15 s for the workers to register ..."
  sleep 15
  cmd_status
}

cmd_status() {
  local json
  if ! json=$(curl -sf "http://$MASTER_IP:8080/json/"); then
    echo "No Spark master answering on $MASTER_IP:8080. Run ./cluster.sh start"
    return 1
  fi
  python3 -c '
import json, sys
d = json.loads(sys.argv[1])
alive = [w for w in d["workers"] if w["state"] == "ALIVE"]
print("master %s: %s, %d workers alive, %d cores" % (d["url"], d["status"], len(alive), sum(w["cores"] for w in alive)))
for w in alive:
    print("  %-16s %d cores  %d MB" % (w["host"], w["cores"], w["memory"]))
' "$json"
}

cmd_stop() {
  local ip
  for ip in $(workers); do
    on "$ip" "$DAEMON stop org.apache.spark.deploy.worker.Worker 1" || true
  done
  bash -c "$DAEMON stop org.apache.spark.deploy.master.Master 1" || true
}

cmd_sync() {
  local ip
  for ip in $(workers); do
    rsync -az --delete --exclude '.git' --exclude 'results*' --exclude 'data/crsp' \
      -e "ssh ${SSH_OPTS[*]}" "$HOME/6650-Final/" "$NODE_USER@$ip:6650-Final/" &&
      echo "synced $ip" &
  done
  wait
}

case "${1:-}" in
  setup) cmd_setup ;;
  start) cmd_start ;;
  status) cmd_status ;;
  stop) cmd_stop ;;
  sync) cmd_sync ;;
  *) echo "usage: $0 setup|start|status|stop|sync" >&2; exit 2 ;;
esac
