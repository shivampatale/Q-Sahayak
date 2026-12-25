import json
from pathlib import Path
from sqlalchemy.orm import Session

from app.config import settings
from app.models import SchemeRecord


def seed_schemes_if_empty(db: Session) -> int:
    existing = db.query(SchemeRecord).count()
    if existing > 0:
        return existing

    path = Path(settings.schemes_file)
    if not path.exists():
        return 0

    raw_schemes = json.loads(path.read_text(encoding="utf-8"))
    for s in raw_schemes:
        record = SchemeRecord(
            scheme_id=s["scheme_id"],
            version_no=s.get("version_no", 1),
            name=s["name"],
            government_level=s["government_level"],
            state=s.get("state", "ALL"),
            category=s["category"],
            status=s.get("status", "active"),
            official_source_url=s["official_source_url"],
            data_json=s,
        )
        db.add(record)
    db.commit()
    return len(raw_schemes)
