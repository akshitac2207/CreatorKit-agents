import logging

from pymongo import MongoClient
from pymongo.database import Database

log = logging.getLogger(__name__)

# Mongoose (api/) uses this database when the URI names none, so match it.
MONGOOSE_DEFAULT_DB = "test"


def database_name(client: MongoClient) -> str:
    try:
        return client.get_default_database().name
    except Exception:  # noqa: BLE001 - pymongo raises ConfigurationError when the URI has no db
        log.warning(
            "MONGODB_URI names no database; using %r like Mongoose does. "
            "Add /<dbname> to the URI in both api/.env and agents/.env to choose one.",
            MONGOOSE_DEFAULT_DB,
        )
        return MONGOOSE_DEFAULT_DB


def connect(uri: str) -> tuple[MongoClient, Database]:
    """Connect to the same database api/ uses."""
    client = MongoClient(uri, tz_aware=True, serverSelectionTimeoutMS=10_000)
    client.admin.command("ping")
    return client, client[database_name(client)]
