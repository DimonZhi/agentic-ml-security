#!/usr/bin/env bash
# Разовая установка стенда ML Engine на чистую Ubuntu 22.04/24.04.
# Запуск из папки ml_engine репозитория, уже лежащего на сервере:
#   sudo STAND_DOMAIN=203-0-113-7.sslip.io ./deploy/setup.sh
# Что делает: Docker, Python venv, образ песочницы, пользователь mlengine,
# systemd-сервис Streamlit (только 127.0.0.1), Caddy с HTTPS и логинами, файрвол.
set -euo pipefail
: "${STAND_DOMAIN:?задайте STAND_DOMAIN, например 203-0-113-7.sslip.io}"
DIR="$(cd "$(dirname "$0")/.." && pwd)"          # .../ml_engine
[ -f "$DIR/ui/app.py" ] || { echo "запускайте из репозитория: ml_engine/deploy/setup.sh"; exit 1; }
[ -f "$DIR/.env" ] || { echo "нет $DIR/.env: cp .env.example .env и впишите OPENROUTER_API_KEY"; exit 1; }

echo "== пакеты"
apt-get update -q
apt-get install -y -q python3 python3-venv python3-pip git curl ufw debian-keyring debian-archive-keyring apt-transport-https gpg

echo "== Docker"
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sh
systemctl enable --now docker

echo "== пользователь mlengine (в группе docker: запускает песочницу)"
id mlengine >/dev/null 2>&1 || useradd --system --create-home --shell /usr/sbin/nologin mlengine
usermod -aG docker mlengine
chown -R mlengine:mlengine "$(dirname "$DIR")"      # весь клон: git pull от mlengine
chmod 600 "$DIR/.env"

echo "== Python venv и зависимости"
sudo -u mlengine python3 -m venv "$DIR/.venv"
sudo -u mlengine "$DIR/.venv/bin/pip" install -q --upgrade pip
sudo -u mlengine "$DIR/.venv/bin/pip" install -q -r "$DIR/requirements.txt"

echo "== образ песочницы (10-20 минут)"
docker image inspect ml-engine-sandbox:1 >/dev/null 2>&1 || docker build -t ml-engine-sandbox:1 "$DIR/sandbox/"

echo "== systemd"
sed "s|__ML_ENGINE_DIR__|$DIR|g" "$DIR/deploy/ml-engine.service" > /etc/systemd/system/ml-engine.service
systemctl daemon-reload
systemctl enable --now ml-engine

echo "== Caddy"
if ! command -v caddy >/dev/null; then
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt > /etc/apt/sources.list.d/caddy-stable.list
  chmod o+r /usr/share/keyrings/caddy-stable-archive-keyring.gpg /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q && apt-get install -y -q caddy
fi
mkdir -p /var/log/caddy && chown caddy:caddy /var/log/caddy
touch /etc/caddy/users.caddy && chown root:caddy /etc/caddy/users.caddy && chmod 640 /etc/caddy/users.caddy
cp "$DIR/deploy/Caddyfile" /etc/caddy/Caddyfile
grep -q '^STAND_DOMAIN=' /etc/default/caddy 2>/dev/null && sed -i "s|^STAND_DOMAIN=.*|STAND_DOMAIN=$STAND_DOMAIN|" /etc/default/caddy \
  || echo "STAND_DOMAIN=$STAND_DOMAIN" >> /etc/default/caddy
mkdir -p /etc/systemd/system/caddy.service.d
printf '[Service]\nEnvironmentFile=/etc/default/caddy\n' > /etc/systemd/system/caddy.service.d/env.conf
systemctl daemon-reload

echo "== файрвол: только SSH и HTTPS (80 нужен Let's Encrypt для выдачи сертификата)"
ufw allow OpenSSH && ufw allow 80/tcp && ufw allow 443/tcp && ufw --force enable

echo
echo "Готово. Дальше:"
echo "  1) логины: sudo $DIR/deploy/add-user.sh dima   (и для каждого эксперта)"
echo "  2) sudo systemctl restart caddy && откройте https://$STAND_DOMAIN"
echo "Логи: journalctl -u ml-engine -f   |   journalctl -u caddy -f"
