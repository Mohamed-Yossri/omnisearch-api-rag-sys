"""Celery application instance. Tasks live in app.tasks (auto-included)."""

from celery import Celery

from app.config import settings

celery_app = Celery(
    "omnisearch",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_track_started=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    worker_max_tasks_per_child=50,  # guard against any slow memory creep
)
