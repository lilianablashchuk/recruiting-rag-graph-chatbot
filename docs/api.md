# Документація REST API — Recruiting Knowledge Hub

Базова адреса локального сервера: `http://127.0.0.1:8000`  
Інтерактивна специфікація OpenAPI (Swagger UI): `http://127.0.0.1:8000/docs`  
Схема OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

---

## 1. Автентифікація, ролі доступу та ліміти

Усі захищені запити (`POST /ask`, `GET /sources/{id}`) вимагають заголовок **`X-API-Key`**.

| API-ключ (`X-API-Key`) | Роль (`role`) | Дозволені рівні `sensitivity` | Опис прав |
|---|---|---|---|
| `candidate-public-key-2026` | `candidate` | `["public"]` | Лише відкриті правила та загальні вимоги |
| `recruiter-internal-key-2026` | `recruiter` | `["public", "internal"]` | Відкриті та внутрішні регламенти ATS |
| `hr-admin-restricted-key-2026` | `hr_admin` | `["public", "internal", "restricted"]` | Повний доступ, включно із зарплатними вилками та затвердженням CFO |

### Ліміти та коди помилок:
- **Rate Limit:** максимум **5 запитів за 60 секунд** на один API-ключ.
- `200 OK` — успішне виконання запиту.
- `401 Unauthorized` — відсутній або недійсний заголовок `X-API-Key`.
- `403 Forbidden` — спроба отримати доступ до документа з рівнем `restricted` або `internal` без відповідної ролі.
- `404 Not Found` — запитаний `source_id` відсутній у базі знань і графі.
- `422 Unprocessable Entity` — помилка валідації вхідних даних Pydantic (наприклад, порожнє або занадто коротке запитання).
- `429 Too Many Requests` — перевищено ліміт частоти запитів (повертає заголовок `Retry-After`).

---

## 2. Ендпоінти

```bash
2.1 GET /health
Перевірка стану сервісу та кількості проіндексованих чанків і вузлів графа (не потребує API-ключа).
curl -X GET "[http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)"

2.2. POST /ask
Пошук відповіді у гібридному сховищі (BM25 + FAISS + CrossEncoder) з опціональним додаванням підграфа знань (use_graph: true) та фільтрацією за правами ролі.

curl -X POST "[http://127.0.0.1:8000/ask](http://127.0.0.1:8000/ask)" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: candidate-public-key-2026" \
  -d "{\"question\": \"Яка вилка зарплат та бонусів у документі Salary Bands 2026?\", \"use_graph\": true}"

curl -X POST "[http://127.0.0.1:8000/ask](http://127.0.0.1:8000/ask)" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: hr-admin-restricted-key-2026" \
  -d "{\"question\": \"Хто має затвердити офер, якщо його сума перевищує бюджет більш ніж на 10%?\", \"use_graph\": true}"

2.3. GET /sources/{source_id}
Отримання повного тексту та метаданих конкретного фрагмента (doc01_ch008) або вузла графа (node:CFO).

curl -X GET "[http://127.0.0.1:8000/sources/doc01_ch008](http://127.0.0.1:8000/sources/doc01_ch008)" \
  -H "X-API-Key: candidate-public-key-2026"

Приклад перевірки заборони доступу (403 Forbidden) при спробі кандидата отримати вузол node:CFO:

curl -X GET "[http://127.0.0.1:8000/sources/node:CFO](http://127.0.0.1:8000/sources/node:CFO)" \
  -H "X-API-Key: candidate-public-key-2026"