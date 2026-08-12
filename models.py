from sqlalchemy import (
    Column,
    Integer,
    String,
    Boolean,
    ForeignKey
)

from sqlalchemy.orm import relationship

from database import Base
from sqlalchemy import DateTime
from datetime import datetime

class User(Base):

    __tablename__ = "users"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    username = Column(
        String,
        unique=True,
        index=True,
        nullable=False
    )

    hashed_password = Column(
        String,
        nullable=False
    )

    # ==============================
    # WebAuthn / Touch ID
    # ==============================

    webauthn_credential_id = Column(
        String,
        nullable=True
    )

    webauthn_public_key = Column(
        String,
        nullable=True
    )

    webauthn_sign_count = Column(
        Integer,
        default=0,
        nullable=False
    )

    # ==============================
    # Relationship
    # ==============================

    tasks = relationship(
        "Task",
        back_populates="owner",
        cascade="all, delete-orphan"
    )


class Task(Base):

    __tablename__ = "tasks"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    title = Column(
        String,
        index=True,
        nullable=False
    )

    description = Column(
        String,
        nullable=True
    )

    deadline = Column(
        String,
        nullable=True
    )

    category = Column(
        String,
        nullable=True
    )

    completed = Column(
        Boolean,
        default=False
    )

    owner_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    owner = relationship(
        "User",
        back_populates="tasks"
    )
class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    role = Column(
        String,
        nullable=False
    )

    content = Column(
        String,
        nullable=False
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    user = relationship("User")