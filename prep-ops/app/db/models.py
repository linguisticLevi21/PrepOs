"""Pydantic models for placement application tracking."""

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict


class ApplicationStatus(str, Enum):
    """Allowed statuses for a placement application."""

    NOT_APPLIED = "Not Applied"
    APPLIED = "Applied"
    OA_PENDING = "OA Pending"
    OA_DONE = "OA Done"
    INTERVIEW = "Interview"
    OFFER = "Offer"
    REJECTED = "Rejected"


class ApplicationCreate(BaseModel):
    """Payload for creating a new application."""

    company: str
    role: str
    deadline: Optional[date] = None
    status: ApplicationStatus = ApplicationStatus.NOT_APPLIED
    notes: Optional[str] = None


class ApplicationUpdate(BaseModel):
    """Payload for partially updating an existing application."""

    company: Optional[str] = None
    role: Optional[str] = None
    deadline: Optional[date] = None
    status: Optional[ApplicationStatus] = None
    notes: Optional[str] = None


class ApplicationResponse(BaseModel):
    """Response representation of a placement application."""

    id: int
    company: str
    role: str
    deadline: Optional[date] = None
    status: ApplicationStatus
    notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
