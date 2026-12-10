#!/usr/bin/env bash
# Generates LABELLED lab traffic: normal use + attacks, each logged with its time.
# Run in WSL while the detector captures with --save-pcap into the same run folder.
#
#   bash lab/collect.sh <run-name> train      # varied settings, for training
#   bash lab/collect.sh <run-name> test       # DIFFERENT tools/settings, for honest testing
#   bash lab/collect.sh <run-name> normal     # ~30 min of normal use only (more Benign examples)
#
# Writes data/lab_runs/<run-name>/attacks.csv: name, start, end, expected, profile, tool, victim_ok
# Settings are randomised on every run, so two "train" runs are never identical.
# Only point this at your own lab VM (192.168.56.10). See COLLECT_DATA.md.
set -u
RUN="${1:?usage: bash lab/collect.sh <run-name> train|test|normal}"
PROFILE="${2:-train}"
VICTIM="${3:-192.168.56.10}"
[[ "$PROFILE" == train || "$PROFILE" == test || "$PROFILE" == normal ]] || { echo "profile must be train, test or normal"; exit 1; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$HERE/data/lab_runs/$RUN"
LOG="$DIR/attacks.csv"
GAP=45                      # quiet seconds between tests
[ "${PROFILE:-}" = normal ] && GAP=10
URL="http://$VICTIM"
mkdir -p "$DIR"
[ -f "$LOG" ] || echo "name,start,end,expected,profile,tool,victim_ok" > "$LOG"

rand() { echo $(( $1 + RANDOM % ($2 - $1 + 1) )); }
pick() { for t in "$@"; do command -v "$t" >/dev/null 2>&1 && { echo "$t"; return; }; done; }

# ---------------------------------------------------------------- checks
missing=""
for t in curl wget nmap hydra slowhttptest ab nikto sshpass; do command -v "$t" >/dev/null || missing="$missing $t"; done
[ -z "$missing" ] || { echo "Missing tools:$missing  (see COLLECT_DATA.md step 3)"; exit 1; }
curl -s -m 5 -o /dev/null "$URL/" || { echo "Victim web server not reachable at $URL"; exit 1; }
read -r -s -p "Lab account password (the one you set in victim_setup.sh): " PW; echo
SSHOPT=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5)
sshpass -p "$PW" ssh "${SSHOPT[@]}" "labuser@$VICTIM" true 2>/dev/null || { echo "SSH login as labuser failed: wrong password?"; exit 1; }
curl -s -m 5 -o /dev/null -w "%{http_code}" -u "webuser:$PW" "$URL/secure/" | grep -q 200 || { echo "Web login failed: run victim_setup.sh again"; exit 1; }
[ "$PROFILE" = normal ] || { echo "Needs sudo once, for the SYN port scan:"; sudo -v || exit 1; }

# wrong-password lists (never containing the real one)
WORDS=/tmp/lab_guesses_$RUN.txt
{ seq -f "guess%04g" 1 400; printf '%s\n' 123456 password admin letmein qwerty welcome monkey dragon; } \
  | grep -vxF -- "$PW" | shuf -n "$(rand 150 300)" > "$WORDS"

wait_for_victim() {   # after a DoS test the server may need a moment
  for _ in $(seq 1 30); do curl -s -m 3 -o /dev/null "$URL/" && return 0; sleep 2; done; return 1
}

run() {   # run <name> <expected family> <tool description> <command...>
  local name="$1" expected="$2" tool="$3"; shift 3
  local ok=yes; wait_for_victim || ok=no
  echo; echo "=== $name  ($expected, $tool)  victim reachable: $ok"
  local start end; start=$(date +%s.%N)
  # stdin from /dev/null: `timeout` runs tools in the background, and a tool that tries to
  # read the keyboard there (nikto does) gets frozen by the shell instead of continuing
  if declare -F "$1" >/dev/null; then "$@" </dev/null >/dev/null 2>&1   # our own function (normal traffic)
  else timeout -k 10 300 "$@" </dev/null >/dev/null 2>&1; fi             # an attack tool, capped at 5 min
  end=$(date +%s.%N)
  echo "$name,$start,$end,$expected,$PROFILE,\"$tool\",$ok" >> "$LOG"
  echo "--- done in $(awk "BEGIN{printf \"%.0f\", $end - $start}") s; quiet for $GAP s"
  sleep "$GAP"
}

# ---------------------------------------------------------------- normal traffic
browse() {   # browse <seconds>: pages, downloads, logins, the odd 404, some parallel fetches
  local until=$(( $(date +%s) + $1 ))
  while [ "$(date +%s)" -lt "$until" ]; do
    case $(rand 1 10) in
      1|2|3) curl -s -o /dev/null "$URL/site/page$(rand 1 40).html" "$URL/site/page$(rand 1 40).html" ;;
      4)     curl -s -o /dev/null "$URL/site/" ;;
      5)     curl -s -o /dev/null --limit-rate "$(rand 200 2000)k" "$URL/files/file_$(shuf -n1 -e 4 16 64 256 1024 4096)k.bin" ;;
      6)     curl -s -o /dev/null -u "webuser:$PW" "$URL/secure/" ;;
      7)     curl -s -o /dev/null "$URL/missing-$(rand 1 999).html" ;;
      8)     for _ in 1 2 3; do curl -s -o /dev/null "$URL/site/page$(rand 1 40).html" & done; wait ;;
      9)     wget -q -r -l1 -np -P "/tmp/labmirror_$RUN" "$URL/site/"; rm -rf "/tmp/labmirror_$RUN" ;;
      10)    curl -s -o /dev/null "$URL/" ;;
    esac
    sleep "$(rand 0 3).$(rand 0 9)"
  done
}
ssh_work() {   # ssh_work <sessions>: real logins doing ordinary things
  for _ in $(seq 1 "$1"); do
    case $(rand 1 3) in
      1) sshpass -p "$PW" ssh "${SSHOPT[@]}" "labuser@$VICTIM" "uptime; df -h; ls -la; sleep $(rand 1 20)" ;;
      2) sshpass -p "$PW" scp "${SSHOPT[@]}" "labuser@$VICTIM:/var/www/html/files/file_$(shuf -n1 -e 64 256 1024)k.bin" /dev/null ;;
      3) sshpass -p "$PW" ssh "${SSHOPT[@]}" "labuser@$VICTIM" "head -c $(rand 10 900)K /dev/urandom" >/dev/null ;;
    esac
    sleep "$(rand 2 15)"
  done
}
normal() { browse "$(rand 150 210)" & ssh_work "$(rand 3 6)"; wait; }

# ---------------------------------------------------------------- the run
echo "Run $RUN ($PROFILE) against $VICTIM -> $LOG"
run normal_1 Benign "browsing + ssh" normal

if [ "$PROFILE" = normal ]; then
  for i in 2 3 4 5 6 7 8; do run "normal_$i" Benign "browsing + ssh" normal; done
elif [ "$PROFILE" = train ]; then
  run port_scan    PortScan   "nmap -sS"            sudo nmap -sS -T"$(rand 3 4)" -p "1-$(rand 1000 4000)" "$VICTIM"
  run service_scan PortScan   "nmap -sV"            nmap -sV --top-ports "$(rand 50 200)" "$VICTIM"
  run ssh_brute    BruteForce "hydra ssh"           hydra -l labuser -P "$WORDS" -t "$(rand 2 6)" -I "ssh://$VICTIM"
  run normal_2 Benign "browsing + ssh" normal
  run web_login    WebAttack  "hydra http-get"      hydra -l webuser -P "$WORDS" -t "$(rand 4 16)" -I "$VICTIM" http-get /secure/
  run web_scan     WebAttack  "nikto"               nikto -h "$URL" -maxtime "$(rand 90 180)s"
  run slow_headers DoS        "slowhttptest -H"     slowhttptest -H -c "$(rand 200 600)" -i "$(rand 5 15)" -r "$(rand 50 150)" -l "$(rand 60 100)" -u "$URL/"
  run slow_body    DoS        "slowhttptest -B"     slowhttptest -B -c "$(rand 200 500)" -i "$(rand 5 15)" -r "$(rand 50 150)" -l "$(rand 60 100)" -u "$URL/site/"
  run http_flood   DoS        "ab"                  ab -q -n "$(rand 10000 30000)" -c "$(rand 20 100)" "$URL/site/index.html"
else
  # different tools or settings than training: does the model generalise?
  run port_scan    PortScan   "nmap -sT connect"    nmap -sT -T3 --top-ports 1000 "$VICTIM"
  run service_scan PortScan   "nmap -sV light"      nmap -sV --version-light -p 1-200 "$VICTIM"
  T=$(pick medusa ncrack hydra)
  case $T in
    medusa) run ssh_brute BruteForce "medusa ssh" medusa -h "$VICTIM" -u labuser -P "$WORDS" -M ssh -t 2 ;;
    ncrack) run ssh_brute BruteForce "ncrack ssh" ncrack --user labuser -P "$WORDS" "ssh://$VICTIM" ;;
    *)      run ssh_brute BruteForce "hydra ssh -t1" hydra -l labuser -P "$WORDS" -t 1 -I "ssh://$VICTIM" ;;
  esac
  run normal_2 Benign "browsing + ssh" normal
  T=$(pick medusa hydra)
  case $T in
    medusa) run web_login WebAttack "medusa http" medusa -h "$VICTIM" -u webuser -P "$WORDS" -M http -m DIR:/secure/ -t 4 ;;
    *)      run web_login WebAttack "hydra http-get -t2" hydra -l webuser -P "$WORDS" -t 2 -I "$VICTIM" http-get /secure/ ;;
  esac
  T=$(pick dirb gobuster nikto)
  case $T in
    dirb)     run web_scan WebAttack "dirb" dirb "$URL/" -S -r ;;
    gobuster) run web_scan WebAttack "gobuster" gobuster dir -q -u "$URL/" -w /usr/share/wordlists/dirb/common.txt ;;
    *)        run web_scan WebAttack "nikto tuned" nikto -h "$URL" -Tuning 123b -maxtime 120s ;;
  esac
  run slow_read    DoS        "slowhttptest -X"     slowhttptest -X -c 300 -r 100 -w 512 -y 1024 -n 5 -z 32 -k 3 -l 90 -u "$URL/files/file_1024k.bin"
  T=$(pick siege ab)
  case $T in
    siege) run http_flood DoS "siege" siege -q -b -c 50 -t 60S "$URL/site/index.html" ;;
    *)     run http_flood DoS "ab keep-alive" ab -q -k -n 20000 -c 50 "$URL/site/index.html" ;;
  esac
fi

[ "$PROFILE" = normal ] || run normal_3 Benign "browsing + ssh" normal
rm -f "$WORDS"
echo; echo "Run $RUN finished. Wait 2 minutes, then stop the detector (Ctrl+C)."
