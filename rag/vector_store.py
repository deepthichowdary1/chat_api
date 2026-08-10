
import os
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

load_dotenv()

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "todo_tasks"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)


# Embedding model
embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)


# Qdrant client
client = QdrantClient(
    url=QDRANT_URL
)


VECTOR_SIZE = 384


def create_collection():
    """
    Create Qdrant collection if it doesn't exist.
    """

    collections = client.get_collections().collections

    exists = any(
        collection.name == COLLECTION_NAME
        for collection in collections
    )

    if not exists:

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )

        print(
            f"Created Qdrant collection: {COLLECTION_NAME}"
        )


def task_to_text(task):
    """
    Convert a Task object into searchable text.
    """

    status = (
        "completed"
        if task.completed
        else "pending"
    )

    return (
        f"Task ID: {task.id}\n"
        f"Title: {task.title}\n"
        f"Status: {status}\n"
        f"Owner ID: {task.owner_id}"
    )


def add_task_to_qdrant(task):
    """
    Create embedding for a task and store it in Qdrant.
    """

    create_collection()

    text = task_to_text(task)

    vector = embedding_model.encode(
        text
    ).tolist()

    point = PointStruct(
        id=task.id,
        vector=vector,
        payload={
            "task_id": task.id,
            "owner_id": task.owner_id,
            "title": task.title,
            "completed": task.completed,
            "text": text
        }
    )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[point]
    )

    print(
        f"Indexed task {task.id}"
    )


def delete_task_from_qdrant(task_id):
    """
    Delete a task from Qdrant.
    """

    create_collection()

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=[task_id]
    )

    print(
        f"Deleted task {task_id} from Qdrant"
    )


def search_tasks(
    query: str,
    owner_id: int,
    limit: int = 5
):
    """
    Semantic search for tasks belonging
    only to the logged-in user.
    """

    create_collection()

    query_vector = embedding_model.encode(
        query
    ).tolist()

    search_result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="owner_id",
                    match=MatchValue(
                        value=owner_id
                    )
                )
            ]
        ),
        limit=limit,
    )

    return search_result.points