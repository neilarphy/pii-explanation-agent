# Деплой сервиса на сервер

Сервер без GPU: в Docker Compose три контейнера — PostgreSQL, приложение (API + собранный фронт) и
Caddy. Caddy берет HTTPS-сертификат Let's Encrypt, закрывает весь сайт логином и паролем (basic auth)
и сам подставляет `X-Access-Token` в запросы к API, поэтому людям нужен только логин. Детектор на
сервер не ставим: демо грузится из готовых логов детектора и ответов агента, новые разборы по кнопке
«Объяснить» идут в LLM через bothub.

## Что нужно

- Linux-сервер с Docker и плагином compose, свободные порты 80 и 443.
- Поддомен с A-записью (и AAAA, если есть IPv6) на IP сервера. Без нее Caddy не получит сертификат.
- Ключ bothub.

## Первый запуск

```bash
# 1. код — ветка main
git clone https://github.com/neilarphy/pii-explanation-agent.git && cd pii-explanation-agent

# 2. логи детектора v5 для демо (~80 МБ): в git их нет, копируем с машины, где их считали
#    (с локальной машины, из корня репозитория); ответы агента уже в git: runs/final, runs/v5-dev
ssh user@server mkdir -p pii-explanation-agent/runs/detector-v5
scp runs/detector-v5/{test-v1,scenarios-v1,ambiguous-v1,hidden-v1,pii-bench,redmadrobot}.jsonl \
    user@server:pii-explanation-agent/runs/detector-v5/

# 3. настройки
cp .env.example .env
openssl rand -hex 32        # → ACCESS_TOKEN
openssl rand -hex 16        # → POSTGRES_PASSWORD
docker run --rm caddy:2.11-alpine caddy hash-password --plaintext 'пароль'   # → BASIC_AUTH_HASH='...'
nano .env                   # LLM_API_KEY, DOMAIN и остальное

# 4. проверить конфиг Caddy до запуска
docker compose run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile

# 5. запуск и демо-данные
docker compose up -d --build
docker compose run --rm app uv run --no-sync python -m scripts.load_demo --reset
```

## Проверка

```bash
docker compose ps                                     # три контейнера running, db healthy
docker compose logs caddy | grep -i certificate       # сертификат получен
curl -sI https://$DOMAIN | head -1                    # 401: без пароля не пускает
curl -s -u hivetrace:пароль https://$DOMAIN/api/sessions | head -c 200   # JSON со списком сессий
```

В браузере: окно логина, затем список сессий; открыть сессию, нажать «Объяснить» у находки без
разбора — ответ агента за 10–40 секунд.

## Обновление и остановка

```bash
git pull && docker compose up -d --build     # новая версия; база в томе pgdata сохраняется
docker compose logs -f app                   # логи приложения
docker compose down                          # остановить (тома с базой и сертификатом остаются)
```

Сменить пароль: новый хэш в `.env`, затем `docker compose up -d caddy`.

## Автодеплой

Workflow `.github/workflows/deploy.yml` запускается после успешного CI на push в `main` (после
слияния PR) и вручную. Он заходит на сервер по SSH и в каталоге репозитория выполняет
`git fetch --prune`, `git checkout main`, перемотку на проверенный в CI коммит (`git merge --ff-only`,
при ручном запуске — на `origin/main`) и `docker compose up -d --build`, затем удаляет висячие образы
и проверяет `docker compose ps` и `curl http://127.0.0.1:8100/api/health` (до минуты ожидания).
Если приложение не ответило, в лог выводятся последние строки `docker compose logs app`, запуск
помечается ошибкой. Демо-данные при деплое не перезагружаются, база в томе `pgdata` остается.
Деплои идут по одному: следующий ждет окончания текущего.

### Однократная настройка сервера

Под пользователем `deploy`:

```bash
# 1. отдельный ключ только для GitHub Actions; restrict запрещает проброс портов, агента и pty
ssh-keygen -t ed25519 -N '' -C github-actions-deploy -f ~/.ssh/github_deploy
printf 'restrict %s\n' "$(cat ~/.ssh/github_deploy.pub)" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys

# 2. вывести приватный ключ, скопировать целиком (с BEGIN/END) в секрет DEPLOY_SSH_KEY,
#    затем удалить его с сервера: копия остается только в секретах GitHub
cat ~/.ssh/github_deploy
rm ~/.ssh/github_deploy

# 3. отпечаток ключа сервера — для сверки со строкой в DEPLOY_KNOWN_HOSTS
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

Требования к серверу: пользователь `deploy` в группе `docker`, `git pull` в каталоге репозитория
работает без пароля (репозиторий публичный, клон по HTTPS), есть `curl`, в рабочей копии нет
локальных правок (`git status` чистый, `.env` в git не входит) — иначе перемотка остановится с
ошибкой и сервис останется на прежней версии.

### Секреты репозитория

Settings → Secrets and variables → Actions → New repository secret (или `gh secret set ИМЯ`):

| Секрет | Значение |
|---|---|
| `DEPLOY_HOST` | IP или имя сервера |
| `DEPLOY_USER` | `deploy` |
| `DEPLOY_PATH` | `/home/deploy/pii-explanation-agent` |
| `DEPLOY_SSH_KEY` | приватный ключ из шага 2 |
| `DEPLOY_KNOWN_HOSTS` | вывод `ssh-keyscan -t ed25519 <host>` с локальной машины; отпечаток (`ssh-keygen -lf -` на этот вывод) должен совпасть с шагом 3 |

Если какого-то секрета нет, запуск сразу завершается ошибкой с его именем.

### Запуск, логи, отключение

```bash
gh workflow run deploy.yml                 # ручной деплой текущего main (или Actions → Deploy → Run workflow)
gh run list --workflow deploy.yml          # последние запуски
gh run view <id> --log                     # лог запуска; на сервере — docker compose logs -f app
gh workflow disable deploy.yml             # выключить автодеплой; включить — gh workflow enable deploy.yml
```

Workflow с триггером `workflow_run` берется из ветки `main`, поэтому автодеплой начинает работать
после слияния PR с этим файлом. Откат — `git revert` коммита в `main`: после CI он доедет на сервер
тем же путем.
