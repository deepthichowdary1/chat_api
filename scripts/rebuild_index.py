from database import SessionLocal
from models import Task

from rag.vector_store import (
    create_collection,
    add_task_to_qdrant
)


def rebuild_index():

    db = SessionLocal()

    try:

        create_collection()

        tasks = db.query(Task).all()

        print(
            f"Found {len(tasks)} tasks"
        )

        for task in tasks:

            add_task_to_qdrant(task)

        print(
            f"Indexed {len(tasks)} tasks"
        )

    finally:

        db.close()


if __name__ == "__main__":
    rebuild_index()