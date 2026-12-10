#!/usr/bin/env bash
# Runs the verification attacks against YOUR OWN lab VM and logs when each one ran.
#
#   bash lab/attacker.sh 192.168.56.10
#
# Run inside WSL Ubuntu. Writes data/lab/attacks.csv (name, start, end, expected
# family), which scripts/score_lab.py compares with the detector's results.
# Only point this at machines you own.
set -u
VICTIM="${1:-192.168.56.10}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HERE/data/lab/attacks.csv"
GAP=90          # quiet seconds between tests, so their flows don't mix
mkdir -p "$(dirname "$OUT")"
[ -f "$OUT" ] || echo "name,start,end,expected" > "$OUT"

run() {   # run <name> <expected family> <command...>
  local name="$1" expected="$2"; shift 2
  echo; echo "=== $name  (expected: $expected) ==="
  local start; start=$(date +%s.%N)
  "$@"
  local end; end=$(date +%s.%N)
  echo "$name,$start,$end,$expected" >> "$OUT"
  echo "--- done; waiting ${GAP}s"; sleep "$GAP"
}

normal_traffic() {
  for i in $(seq 1 60); do
    curl -s -o /dev/null "http://$VICTIM/"; curl -s -o /dev/null "http://$VICTIM/nothing-$i"; sleep 1
  done
}

# 200 wrong passwords; the lab user's real password is not in the list
seq -f "guess%04g" 1 200 > /tmp/lab_passwords.txt

echo "Victim: $VICTIM   log: $OUT"
ping -c 4 -W 2 "$VICTIM" >/dev/null || { echo "Cannot reach $VICTIM - check the VM network (VERIFICATION.md step 2)"; exit 1; }

run normal       Benign      normal_traffic
run port_scan    PortScan    sudo nmap -sS -p 1-1000 -T4 "$VICTIM"
run service_scan PortScan    nmap -sV --top-ports 100 "$VICTIM"
run ssh_brute    BruteForce  hydra -l labuser -P /tmp/lab_passwords.txt -t 4 -I "ssh://$VICTIM"
run slowloris    DoS         slowhttptest -c 500 -H -i 10 -r 100 -t GET -u "http://$VICTIM/" -x 24 -p 3 -l 90
run http_flood   DoS         ab -q -n 20000 -c 50 "http://$VICTIM/"
run web_scan     WebAttack   nikto -h "http://$VICTIM" -maxtime 180s
echo; echo "All tests finished. Stop the detector (Ctrl+C) about 2 minutes from now, then score."
