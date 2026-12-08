"""Seed realistic 7th-semester campus placement applications into SQLite."""

import argparse
from datetime import date, timedelta
from typing import Optional

from app.db import database as db


def _build_demo_records(today: date) -> list[dict[str, Optional[str]]]:
    """Build 9 realistic placement application records relative to today."""
    return [
        {
            "company": "Flipkart",
            "role": "SDE-1 (GRiD Track)",
            "deadline": (today - timedelta(days=3)).isoformat(),
            "status": "Not Applied",
            "notes": "Overdue portal form; check TPO announcement for extension.",
        },
        {
            "company": "Goldman Sachs",
            "role": "Engineering Analyst",
            "deadline": (today - timedelta(days=1)).isoformat(),
            "status": "OA Pending",
            "notes": "HackerRank OA invite; revise DP, probability, and SQL.",
        },
        {
            "company": "Amazon",
            "role": "SDE-1 (University Grad)",
            "deadline": (today + timedelta(days=1)).isoformat(),
            "status": "OA Pending",
            "notes": "115-min OA on HackerEarth; review 3D BFS and Leadership Principles.",
        },
        {
            "company": "Google",
            "role": "SDE Intern",
            "deadline": (today + timedelta(days=2)).isoformat(),
            "status": "Applied",
            "notes": "Referral submitted; focus on Graphs, Trees, and DP.",
        },
        {
            "company": "Microsoft",
            "role": "Software Engineer Intern",
            "deadline": (today + timedelta(days=3)).isoformat(),
            "status": "Interview",
            "notes": "Cleared Codility OA; prep LLD Parking Lot and Merge K Lists.",
        },
        {
            "company": "Atlassian",
            "role": "SDE-1",
            "deadline": (today + timedelta(days=6)).isoformat(),
            "status": "Applied",
            "notes": "Focus on clean modular code, Rate Limiter LLD, and Atlassian values.",
        },
        {
            "company": "Razorpay",
            "role": "Backend Engineer Intern",
            "deadline": (today + timedelta(days=11)).isoformat(),
            "status": "OA Done",
            "notes": "Solved 3/3 OA problems; waiting for interview shortlist.",
        },
        {
            "company": "Uber",
            "role": "SDE Intern",
            "deadline": (today + timedelta(days=16)).isoformat(),
            "status": "Not Applied",
            "notes": "Draft tailored resume emphasizing distributed backend project.",
        },
        {
            "company": "Adobe",
            "role": "Product Intern",
            "deadline": (today - timedelta(days=10)).isoformat(),
            "status": "Rejected",
            "notes": "Eliminated after Round 1; revise OS virtual memory & DBMS indexing.",
        },
    ]


def seed_demo_data(reset: bool = False) -> tuple[int, int]:
    """Insert demo applications into SQLite, skipping existing (company, role) pairs."""
    db.init_db()
    if reset:
        conn = db.get_connection()
        try:
            conn.execute("DELETE FROM applications")
            conn.commit()
        finally:
            conn.close()

    existing = {
        (row["company"].strip().lower(), row["role"].strip().lower())
        for row in db.get_applications()
    }

    inserted = 0
    skipped = 0
    for record in _build_demo_records(date.today()):
        key = (record["company"].lower(), record["role"].lower())
        if key in existing:
            skipped += 1
            continue
        db.create_application(
            company=record["company"] or "",
            role=record["role"] or "",
            deadline=record["deadline"],
            status=record["status"] or "Not Applied",
            notes=record["notes"] or "",
        )
        inserted += 1

    return inserted, skipped


def main() -> None:
    """CLI entrypoint for seeding demo data."""
    parser = argparse.ArgumentParser(description="Seed demo placement applications.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing applications before seeding.",
    )
    args = parser.parse_args()

    inserted, skipped = seed_demo_data(reset=args.reset)
    print(f"Seed complete: {inserted} inserted, {skipped} skipped (already present).")


if __name__ == "__main__":
    main()
