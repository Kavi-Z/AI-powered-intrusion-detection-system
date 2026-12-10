#!/usr/bin/env bash
# Prepares the lab VICTIM VM for data collection. Run it ON THE VM:
#
#   sudo bash victim_setup.sh            (lab network card assumed to be enp0s8)
#   sudo bash victim_setup.sh enp0s3     (if yours has another name: see `ip -br link`)
#
# What it does (all safe to repeat):
#   * permanent lab address 192.168.56.10 on the lab card (survives reboots)
#   * SSH + Apache running now and at boot
#   * a small website with pages and files of many sizes, so "normal" lab traffic
#     is varied, not one identical page
#   * a password-protected area /secure/ for the web-login test
#   * the account labuser, used for normal SSH sessions and as the guessing target
# Only use this VM for the lab: it is deliberately an easy target.
set -euo pipefail
IF="${1:-enp0s8}"
[ "$(id -u)" = 0 ] || { echo "Run with sudo"; exit 1; }

read -r -s -p "Choose a password for the lab accounts (labuser, webuser): " PW; echo
[ -n "$PW" ] || { echo "Empty password"; exit 1; }

echo "== packages"
if dpkg -s openssh-server apache2 apache2-utils >/dev/null 2>&1; then
  echo "   already installed (no internet needed)"
else
  echo "   installing (needs internet; can take a few minutes on a slow connection)"
  apt-get update -qq
  apt-get install -y -qq openssh-server apache2 apache2-utils >/dev/null
fi

echo "== permanent lab address on $IF"
ip link show "$IF" >/dev/null || { echo "No card called $IF. Check: ip -br link"; exit 1; }
nmcli -t -f NAME con show | grep -qx lab || \
  nmcli con add type ethernet ifname "$IF" con-name lab ipv4.method manual \
        ipv4.addresses 192.168.56.10/24 ipv6.method disabled >/dev/null
nmcli con up lab >/dev/null

echo "== services"
systemctl enable --now ssh apache2 >/dev/null 2>&1

echo "== lab account labuser"
id labuser >/dev/null 2>&1 || useradd -m -s /bin/bash labuser
echo "labuser:$PW" | chpasswd

echo "== website content"
W=/var/www/html
mkdir -p "$W/files" "$W/site" "$W/secure"
for kb in 1 4 16 64 256 1024 4096 16384; do
  [ -f "$W/files/file_${kb}k.bin" ] || head -c "${kb}K" /dev/urandom > "$W/files/file_${kb}k.bin"
done
{
  echo "<html><head><title>Lab site</title></head><body><h1>Lab site</h1><ul>"
  for i in $(seq 1 40); do
    head -c $(( (RANDOM % 60 + 1) * 500 )) /dev/urandom | base64 -w 120 | \
      sed "1i <html><body><h1>Page $i</h1><pre>" | sed '$a </pre></body></html>' > "$W/site/page$i.html"
    echo "<li><a href=\"page$i.html\">Page $i</a></li>"
  done
  echo "</ul></body></html>"
} > "$W/site/index.html"
echo "<html><body><h1>Members area</h1></body></html>" > "$W/secure/index.html"

echo "== password-protected /secure/ (user webuser)"
htpasswd -bc /etc/apache2/lab.htpasswd webuser "$PW" >/dev/null 2>&1
cat > /etc/apache2/conf-available/lab-secure.conf <<'CONF'
<Directory /var/www/html/secure>
    AuthType Basic
    AuthName "Lab members"
    AuthUserFile /etc/apache2/lab.htpasswd
    Require valid-user
</Directory>
CONF
a2enconf -q lab-secure >/dev/null
systemctl reload apache2

echo
ip -br addr show "$IF"
systemctl is-active ssh apache2 | paste -sd' ' | sed 's/^/services: /'
echo "Victim ready. Remember the password: the collection script asks for it."
