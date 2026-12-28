# Стенд ML Engine на сервере

Учебный стенд для нескольких экспертов: одна Linux-ВМ в облаке, Streamlit за Caddy (HTTPS и логин у каждого эксперта), обучение в той же Docker-песочнице, что и на Mac. Агент ходит в OpenRouter, поэтому на стенд загружаются только открытые или учебные данные.

```
эксперт ──HTTPS + логин──► Caddy :443 ──X-Remote-User──► Streamlit 127.0.0.1:8501 ──► docker run (песочница, без сети)
```

## Что нужно

- ВМ с Ubuntu 22.04 или 24.04: 8 vCPU, 32 ГБ RAM, 100 ГБ диска. Одно обучение берёт до 8 ГБ и 3 CPU (`ENGINE_SANDBOX_MEMORY`, `ENGINE_SANDBOX_CPUS` в `ml-engine.service`), два эксперта одновременно берут вдвое больше.
- Открытые порты в файрволе облака: 22 (лучше только со своего IP), 80 и 443.
- Домен, который смотрит на IP ВМ. Своего домена нет: подойдёт `203-0-113-7.sslip.io` (IP через дефисы), Let's Encrypt выдаёт на него сертификат.
- Ключ OpenRouter. В настройках ключа на openrouter.ai поставь лимит расходов: ключ на всех экспертов один.

## Установка

```bash
# на сервере
git clone https://github.com/DimonZhi/agentic-ml-security.git /opt/agentic-ml-security
cd /opt/agentic-ml-security/ml_engine
cp .env.example .env && nano .env            # OPENROUTER_API_KEY=..., MODEL=...
sudo STAND_DOMAIN=203-0-113-7.sslip.io ./deploy/setup.sh
sudo ./deploy/add-user.sh dima               # спросит пароль
sudo ./deploy/add-user.sh expert1            # и так для каждого эксперта
```

Открой `https://<домен>`, браузер спросит логин и пароль.

Если изменения ещё не запушены в GitHub, вместо `git clone` скопируй папку с Mac: `rsync -a --exclude .venv --exclude mlruns --exclude mlflow.db --exclude workspaces --exclude redteam/runs ml_engine/ user@server:/opt/agentic-ml-security/ml_engine/`.

`setup.sh` ставит Docker, Python venv, собирает образ песочницы, создаёт пользователя `mlengine` (он запускает Streamlit и песочницу), systemd-сервис `ml-engine`, Caddy и включает файрвол `ufw` (22, 80, 443).

## Кто что видит

Режим включается переменной `STAND_MODE=server` в `ml-engine.service`. Логин стенду передаёт Caddy после проверки пароля. Streamlit слушает только 127.0.0.1, поэтому зайти мимо Caddy или подделать логин заголовком нельзя.

| | эксперт | админ (`STAND_ADMINS`) |
|---|---|---|
| задачи | свои (созданные им на вкладке «Новая задача») и общие из `STAND_SHARED_TASKS` | все |
| чат с агентом, прогоны, аппрув | да, аппрув подписывается его логином | да |
| скачать модель прогона с вердиктом `passed` | да, zip: предиктор AutoGluon, код, конфиг, вердикт | да |
| «Защиты и red-team» | нет | да |

Общие задачи видят все, и сессия чата у задачи одна, поэтому удобнее, чтобы каждый эксперт создал свою задачу (например, по примеру Telco: галочка на вкладке «Новая задача»). Лимит оценок на отложенной выборке тоже считается на задачу.

Поменять админов или общие задачи: `sudo systemctl edit ml-engine` (или правка `/etc/systemd/system/ml-engine.service`), затем `sudo systemctl restart ml-engine`.

## Обслуживание

| что | команда |
|---|---|
| логи стенда | `journalctl -u ml-engine -f` |
| логи входа | `/var/log/caddy/ml-engine.log` |
| обновить код | `cd /opt/agentic-ml-security && sudo -u mlengine git pull && sudo systemctl restart ml-engine` |
| новый эксперт или пароль | `sudo ./deploy/add-user.sh <логин>` |
| убрать эксперта | удалить его строку в `/etc/caddy/users.caddy`, `sudo systemctl restart caddy` |
| место на диске | модели лежат в `ml_engine/mlruns/`, база в `ml_engine/mlflow.db`; перед показом сделай снапшот диска ВМ |

## Ограничения

- Пользователь `mlengine` в группе docker, а это фактически root на ВМ. Поэтому ВМ отдельная, без других сервисов и секретов.
- Изоляция песочницы на уровне обычного Docker. Для реальных данных банка нужны внутренний LLM-шлюз, gVisor или отдельная VM и согласование.
- Очереди обучений нет: если несколько экспертов запустят обучение одновременно, контейнеры делят CPU и память ВМ.
- Предиктор AutoGluon в архиве это pickle. Открывать его стоит только там, где доверяешь этому прогону.
