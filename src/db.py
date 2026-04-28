import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "CompSciencePub.sqlite"


def get_connection():
    return sqlite3.connect(DB_PATH)


def load_articles() -> pd.DataFrame:
    """
    Returns a DataFrame with one row per article that has an abstract.
    Columns: AcademicRecordId, PublicationId, AbstractText, PublicationName
    """
    query = """
        SELECT
            ar.AcademicRecordId,
            ar.PublicationId,
            ara.AbstractText,
            p.Name AS PublicationName
        FROM AcademicRecord ar
        JOIN AcademicRecordAbstract ara ON ar.AcademicRecordId = ara.AcademicRecordId
        JOIN Publication p ON ar.PublicationId = p.PublicationId
        WHERE ara.AbstractText IS NOT NULL
          AND TRIM(ara.AbstractText) != ''
    """
    with get_connection() as con:
        return pd.read_sql_query(query, con)


def load_keywords() -> pd.DataFrame:
    """Returns author keywords joined to records."""
    query = """
        SELECT ark.AcademicRecordId, ak.Name AS Keyword
        FROM AcademicRecordKeyword ark
        JOIN AcademicKeyword ak ON ark.AcademicKeywordId = ak.AcademicKeywordId
    """
    with get_connection() as con:
        return pd.read_sql_query(query, con)


def load_subjects() -> pd.DataFrame:
    """Returns Web of Science subjects joined to records."""
    query = """
        SELECT ars.AcademicRecordId, asu.NameEn AS Subject
        FROM AcademicRecordSubject ars
        JOIN AcademicSubject asu ON ars.AcademicSubjectId = asu.AcademicSubjectId
    """
    with get_connection() as con:
        return pd.read_sql_query(query, con)


def load_publications() -> pd.DataFrame:
    """Returns all journals with their article counts."""
    query = """
        SELECT p.PublicationId, p.Name, p.Abbreviation, p.ISSN,
               COUNT(ar.AcademicRecordId) AS ArticleCount
        FROM Publication p
        LEFT JOIN AcademicRecord ar ON p.PublicationId = ar.PublicationId
        GROUP BY p.PublicationId
        ORDER BY ArticleCount DESC
    """
    with get_connection() as con:
        return pd.read_sql_query(query, con)
