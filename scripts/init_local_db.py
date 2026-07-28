"""Create a minimal SQLite analytics_local.db with one snapshot and sample rows.
Run with: python scripts/init_local_db.py
"""
from datetime import date
import sqlite3

DB = "analytics_local.db"
SNAP = '2026-06-01'

COLUMNS = [
    'snapshot_date TEXT',
    'CUSTOMER_NO TEXT',
    'CHURN INTEGER',
]
# Add numeric features
NUM = [
    "AGE",
    "ANCIENNETE_MOIS",
    "SALARY",
    "SCORE_KYC_NUM",
    "KYC_COMPLETE_FLAG",
    "NB_COMPTES_TOTAL",
    "NB_PRODUITS_LENDING",
    "NB_PRODUITS_DEPOSITS",
    "NB_PRODUITS_ACCOUNTS",
    "NB_PRODUITS_DISTINCTS",
    "TOTAL_CREDIT_AMOUNT",
    "SOLDE_TOTAL_DATA",
    "SOLDE_MOYEN_DATA",
    "SOLDE_ATB_MOYEN",
    "SOLDE_ATB_MIN",
    "NB_SOLDE_NEG",
    "NB_TX_6M",
    "NB_TX_PAR_MOIS",
    "MONTANT_TX_MOY",
    "MONTANT_ENTRANT",
    "MONTANT_SORTANT",
    "RATIO_ENT_SORT",
]
CAT = [
    "NATURE_CLIENT",
    "MARITAL_STATUS",
    "PARTYCLASS",
    "NATIONALITY",
]

for n in NUM:
    COLUMNS.append(f"{n} REAL")
for c in CAT:
    COLUMNS.append(f"{c} TEXT")

CREATE_SQL = f"CREATE TABLE IF NOT EXISTS customer_features ({', '.join(COLUMNS)});"

def _make_row(cust_id: str, churn: int, nums: list[float], cats: list[str]):
    return tuple([SNAP, cust_id, churn] + nums + cats)

SAMPLE_ROWS = [
    _make_row(
        'CUST001',
        0,
        [34, 24, 1200.0, 0.5, 1, 2, 0, 1, 3, 1000.0, 800.0, 700.0, 0.0, 0, 10, 2, 50.0, 60.0, 40.0, 1.2, 0.0, 0.0],
        ['RETAIL', 'M', 'A', 'TN'],
    ),
    _make_row(
        'CUST002',
        1,
        [52, 60, 3000.0, 0.8, 1, 1, 1, 1, 5000.0, 4500.0, 4000.0, 100.0, 2, 5, 1, 200.0, 300.0, 250.0, 0.8, 0.0, 0.0, 0.0],
        ['RETAIL', 'F', 'B', 'TN'],
    ),
]

INSERT_SQL = (
    "INSERT INTO customer_features (" + ",".join([
        'snapshot_date','CUSTOMER_NO','CHURN'] + NUM + CAT
    ) + ") VALUES (" + ",".join(["?" for _ in range(3 + len(NUM) + len(CAT))]) + ")"
)

def _generate_samples(n: int = 20) -> list[tuple]:
    samples = []
    for i in range(n):
        cust = f"CUST{i:03d}"
        churn = i % 2  # alternating 0/1 for balance
        # simple deterministic numeric features
        nums = [20 + i, 12 + i, 1000.0 + i * 10, 0.5, 1, 1 + (i % 3), 0, 1, 2, 100.0 + i,
                200.0 + i, 150.0 + i, 50.0, 0, 1 + (i % 4), i % 3, 5 + i, 1 + (i % 2),
                10.0 + i, 20.0 + i, 15.0 + i, 1.0]
        cats = ['RETAIL', 'M' if (i % 2 == 0) else 'F', 'A', 'TN']
        samples.append(_make_row(cust, churn, nums, cats))
    return samples


if __name__ == '__main__':
    rows = _generate_samples(20)
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS customer_features")
    cur.execute(CREATE_SQL)
    cur.executemany(INSERT_SQL, rows)
    conn.commit()
    conn.close()
    print(f"Created {DB} with {len(rows)} rows for snapshot {SNAP}")
