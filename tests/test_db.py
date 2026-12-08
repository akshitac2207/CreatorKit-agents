from pymongo import MongoClient

from app.db import database_name


def test_uses_the_database_named_in_the_uri():
    client = MongoClient("mongodb://localhost:1/creatorkit", connect=False)
    assert database_name(client) == "creatorkit"


def test_falls_back_to_mongooses_default_when_uri_names_none():
    client = MongoClient("mongodb://localhost:1/", connect=False)
    assert database_name(client) == "test"
