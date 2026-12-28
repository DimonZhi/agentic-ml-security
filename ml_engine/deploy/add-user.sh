#!/usr/bin/env bash
# Добавить или сменить пароль эксперта: sudo ./add-user.sh expert1
# Пароль спросит caddy, в файл пишется только bcrypt-хеш.
set -euo pipefail
user="${1:?логин: латиница, цифры, дефис}"
[[ "$user" =~ ^[a-z0-9][a-z0-9-]{1,30}$ ]] || { echo "логин: латиница в нижнем регистре, цифры, дефис"; exit 1; }
hash="$(caddy hash-password)"
f=/etc/caddy/users.caddy
touch "$f"
sed -i "/^${user} /d" "$f"
echo "${user} ${hash}" >> "$f"
systemctl restart caddy   # restart, а не reload: так Caddy перечитает и STAND_DOMAIN
echo "готово: $user"
