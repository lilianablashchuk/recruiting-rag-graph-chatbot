import sys
from pathlib import Path
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.main import app, retriever

client = TestClient(app)


def run_api_demo():
    print("Демонстрація Результату 3: Тестування FastAPI REST API\n")

    r_health = client.get("/health")
    print(f"1. GET /health -> статус {r_health.status_code}: {r_health.json()}\n")

    r_unauth = client.post("/ask", json={"question": "Який SLA розгляду резюме?"})
    print(f"2. POST /ask без ключа -> статус {r_unauth.status_code}: {r_unauth.json()['detail']}\n")

    r_val = client.post(
        "/ask",
        headers={"X-API-Key": "candidate-public-key-2026"},
        json={"question": "Hi"},
    )
    print(f"3. POST /ask невалідний вхід (Pydantic) -> статус {r_val.status_code}\n")

    salary_q = {"question": "Яка вилка зарплат та бонусів у документі Salary Bands 2026?", "use_graph": True}

    r_cand = client.post("/ask", headers={"X-API-Key": "candidate-public-key-2026"}, json=salary_q)
    d_cand = r_cand.json()
    print(f"4a. Роль candidate (public) -> статус {r_cand.status_code}")
    print(f"    Відповідь: {d_cand['answer']}\n")

    r_admin = client.post("/ask", headers={"X-API-Key": "hr-admin-restricted-key-2026"}, json=salary_q)
    d_admin = r_admin.json()
    print(f"4b. Роль hr_admin (restricted) -> статус {r_admin.status_code}")
    print(f"    Відповідь: {d_admin['answer']}\n")

    public_chunk_id = next(
        c["chunk_id"] for c in retriever.chunks if c.get("sensitivity", "public") == "public"
    )

    r_src_ok = client.get(f"/sources/{public_chunk_id}", headers={"X-API-Key": "candidate-public-key-2026"})
    print(f"5a. GET /sources/{public_chunk_id} (candidate) -> статус {r_src_ok.status_code}: {r_src_ok.json()['section']}")

    r_src_403 = client.get("/sources/node:CFO", headers={"X-API-Key": "candidate-public-key-2026"})
    print(f"5b. GET /sources/node:CFO (candidate) -> статус {r_src_403.status_code}: {r_src_403.json()['detail']}")

    r_src_404 = client.get("/sources/doc99_ch999", headers={"X-API-Key": "candidate-public-key-2026"})
    print(f"5c. GET /sources/doc99_ch999 -> статус {r_src_404.status_code}: {r_src_404.json()['detail']}\n")

    print("6. Перевірка Rate Limit (ліміт 5 запитів за 60 с для candidate):")
    for i in range(1, 4):
        r_lim = client.get(f"/sources/{public_chunk_id}", headers={"X-API-Key": "candidate-public-key-2026"})
        print(f"   Додатковий запит {i} -> статус {r_lim.status_code}")


if __name__ == "__main__":
    run_api_demo()