# AI Gym Journal

Личный дневник тренажёров в Telegram. В первую тренировку продиктуйте название станции и подходы. В следующую откройте «Мои тренажёры», выберите станцию и нажмите «Повторить как тогда» или сообщите, что изменилось. Бот понимает русский текст и голосовые сообщения в личном чате.

## Запуск

На хосте нужны Docker Engine и Docker Compose v2. Python 3.12 и FFmpeg входят в образ приложения.

1. В Telegram откройте [@BotFather](https://t.me/BotFather), отправьте `/newbot`, задайте имя и username. Скопируйте выданный токен.
2. Получите ключ шлюза для разбора текста. В примере настроен OpenRouter. Голос по умолчанию распознаётся локально.
3. Выполните команды ниже из каталога проекта. После копирования примера укажите ключи и задайте пароль базы до первого запуска.

```sh
cp .env.example .env
# Заполните TELEGRAM_BOT_TOKEN, LLM_API_KEY и POSTGRES_PASSWORD в .env
docker compose up --build -d
docker compose ps -a
docker compose logs bot
```

Дождитесь статуса healthy у `db` и, в локальном режиме, у `stt`. Контейнер `migrate` должен завершиться с кодом 0. Один экземпляр `bot` получает обновления через long polling. Используйте отдельный токен на развёртывание. При диагностике подключения к базе посмотрите `docker compose logs migrate db`.

Для проверки отправьте боту голосовое «Жим у окна, 60 на 12, 70 на 8». Ожидается карточка с двумя нумерованными подходами. Затем отправьте текст «70 на 7». Третий подход появится в той же карточке. Откройте `/history` и выберите станцию. Проверить сохранность журнала и незавершённого уточнения можно после `docker compose restart bot` или обычного `docker compose down` и повторного `docker compose up -d`. База хранится в именованном томе `gym-data`. Флаг `down -v` удаляет том вместе с дневником.

## Настройки AI и времени

Распознавание голоса переключается одной строкой в `.env`. После изменения выполните `docker compose up --build -d`.

- `STT_BACKEND=local` запускает контейнер `stt`. Бот передаёт ему WAV внутри сети Compose по адресу `http://stt:8080/v1/audio/transcriptions`. Модель GigaAM-v3 E2E CTC работает на CPU. Первая сборка скачивает около 225 МБ весов INT8 и включает их в образ. [Исходная модель](https://huggingface.co/ai-sage/GigaAM-v3) · [ONNX-версия](https://huggingface.co/istupakov/gigaam-v3-onnx)
- `STT_BACKEND=api` отправляет аудио внешнему шлюзу. Compose останавливает локальный контейнер и освобождает память. Для отдельного провайдера задайте его URL, ключ и имя модели в переменных `STT_*` ниже.

| Переменные | Назначение |
|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Базовый URL шлюза, Bearer-ключ и модель для `/chat/completions`. Модели нужна поддержка строгого `response_format.json_schema`. |
| `STT_BASE_URL`, `STT_API_KEY`, `STT_MODEL` | В режиме `api` задают базовый URL, Bearer-ключ и модель для `/audio/transcriptions`. Пустые URL и ключ независимо наследуются из настроек LLM. Шлюз должен поддерживать multipart WAV. Модель по умолчанию — `openai/whisper-large-v3`. |
| `APP_TIMEZONE` | Часовой пояс IANA для тренировочной даты. По умолчанию `Europe/Moscow`. |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | Подключение бота и Alembic к PostgreSQL 16 по внутреннему имени `db`. Порт базы доступен внутри сети Compose. |

Можно указать дату тренировки словами («вчера», «позавчера») или числом. Относительные даты определяются по локальной дате исходного сообщения Telegram. Без указанной даты запись относится к дню сообщения. Для нажатия кнопки используется время получения callback, так как Telegram присылает дату сообщения с кнопкой. Технические метки сохраняются в UTC. Голос проходит через FFmpeg и сервис распознавания речи. Сервис разбора получает текст или расшифровку и контекст текущего диалога. Временное аудио удаляется после обработки. Лимит голосового составляет 90 секунд и 8 МиБ. [Распознавание речи OpenRouter](https://openrouter.ai/docs/guides/overview/multimodal/stt) · [Structured Outputs](https://openrouter.ai/docs/guides/features/structured-outputs) · [Telegram CallbackQuery](https://core.telegram.org/bots/api#callbackquery)

## Как вести дневник

- Начать можно первым сообщением или командой `/start`. Назовите станцию своими словами. Если пришли только числа, бот сохранит черновик и спросит название.
- Вес без единицы считается в килограммах. Можно указать «12,5 на руку», «20 на сторону» или «с собственным весом». Для подхода с собственным весом достаточно повторов.
- В одном сообщении можно описать несколько упражнений, например «Вчера жим 60 на 10 и тяга 45 на 12». Бот отправит отдельную карточку для каждого упражнения. Если данных не хватает, он сохранит черновик всего сообщения и задаст уточнение перед записью. В течение дня следующие подходы добавляются к выбранной станции. Фраза «в следующий раз попробую 75» попадает в план.
- Через «Мои тренажёры» или `/history` можно посмотреть записи и выбрать станцию. Повтор создаёт сегодняшнюю карточку по последней активной записи более ранней даты. Замечания, RIR и план нужно сообщить заново.
- Чтобы поправить результат за выбранную дату, нажмите «Исправить» на карточке. Например, напишите «В последнем восемь». Кнопка «Отменить последнее изменение» откатывает правку, последний добавленный блок или создание карточки. Команда `/cancel` закрывает незавершённый ввод.

## Разработка и тесты

```sh
docker compose --profile test run --build --rm tests
```

Команда запускает отдельную PostgreSQL `test-db`, применяет миграции и выполняет pytest. Для тестов достаточно Docker Compose. Telegram и AI заменены транспортными фикстурами, обработчики aiogram, преобразование OGG в WAV, слой диалога, SQL-транзакции и PostgreSQL работают в контейнерах. Параметры подключения к тестовой БД заданы в профиле. Удалить контейнер временной тестовой базы после прогона можно командой `docker compose --profile test rm -sf test-db`.

Проверка чистого старта и перезапуска выполняется отдельно. Она запускает настоящий процесс long polling с локальными HTTP-фикстурами, проверяет карточку и черновик после рестарта бота, повторного создания контейнеров и повторной миграции. Скрипт создаёт временный проект Compose и удаляет его том по завершении.

```sh
sh tests/compose_smoke.sh
```

Точка входа — `gym/bot.py`. В `gym/ai.py` описаны команда и HTTP-адаптеры, в `gym/prompt.py` хранится системный промпт. За диалоги и кнопки отвечает `gym/dialog.py`, за ревизии и рабочие значения — `gym/domain.py`. Миграция лежит в `alembic/versions`, версии зависимостей зафиксированы в `requirements.lock`. Изменения карточки, результат Telegram update, события и новое состояние диалога фиксируются до отправки ответа.

## Отчёт пилота

Запрос возвращает по строке на участника. Дата первой записи берётся из событий, число активных дат — из карточек с учётом отмены. Третий показатель отмечает явное открытие станции в более поздний тренировочный день. Четвёртый требует последующего сохранения хотя бы одного подхода на той же станции в этот день. Открытие списка станций и автоматический ответ после сохранения просмотром станции не считаются. Бот не наблюдает чтение старого сообщения без взаимодействия.

```sh
docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < sql/pilot.sql
```

```sql
WITH event_facts AS (
    SELECT id, user_id, event_type,
           (properties ->> 'training_date')::date AS training_date,
           (properties ->> 'station_id')::bigint AS station_id,
           (properties ->> 'set_count')::integer AS set_count,
           properties ->> 'input_type' AS input_type
    FROM events
    WHERE event_type IN ('entry_saved', 'history_requested')
), first_save AS (
    SELECT DISTINCT ON (user_id)
           user_id, id AS event_id, training_date AS first_save_date
    FROM event_facts
    WHERE event_type = 'entry_saved'
    ORDER BY user_id, id
), active_dates AS (
    SELECT user_id, count(DISTINCT training_date) AS active_training_dates
    FROM entries
    WHERE deleted_at IS NULL
    GROUP BY user_id
), later_history AS (
    SELECT h.*
    FROM event_facts AS h
    JOIN first_save AS f ON f.user_id = h.user_id
    WHERE h.event_type = 'history_requested'
      AND h.input_type IN ('text', 'voice', 'button')
      AND h.training_date > f.first_save_date
      AND h.id > f.event_id
)
SELECT u.id AS user_id,
       f.first_save_date,
       coalesce(a.active_training_dates, 0) AS active_training_dates,
       EXISTS (
           SELECT 1 FROM later_history AS h WHERE h.user_id = u.id
       ) AS returned_later_for_history,
       EXISTS (
           SELECT 1
           FROM later_history AS h
           JOIN event_facts AS s
             ON s.user_id = h.user_id
            AND s.event_type = 'entry_saved'
            AND s.set_count > 0
            AND s.station_id = h.station_id
            AND s.training_date = h.training_date
            AND s.id > h.id
           WHERE h.user_id = u.id
       ) AS saved_after_history_same_station
FROM users AS u
LEFT JOIN first_save AS f ON f.user_id = u.id
LEFT JOIN active_dates AS a ON a.user_id = u.id
ORDER BY u.id;
```
