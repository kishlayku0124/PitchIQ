
import os
import json
import math
import requests

from pathlib import Path
from datetime import datetime, date
from urllib.parse import urlparse
from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parent

TABLE_KEYS = {
    "historical_matches": (
        "season",
        "match_date",
        "home_team",
        "away_team"
    ),
    "prediction_history": (
        "match_id",
        "model_version"
    ),
    "published_snapshots": (
        "season_start",
    ),
    "refresh_metadata": (
        "metadata_key",
    )
}


class CloudStorageError(RuntimeError):
    pass


def get_cloud_config():

    config = dotenv_values(PROJECT_ROOT / ".env")

    url = (
        os.getenv("SUPABASE_URL")
        or config.get("SUPABASE_URL")
        or ""
    ).strip().rstrip("/")

    secret = (
        os.getenv("SUPABASE_SECRET_KEY")
        or config.get("SUPABASE_SECRET_KEY")
        or ""
    ).strip()

    parsed = urlparse(url)

    if (
        parsed.scheme != "https"
        or parsed.netloc !=
           "kumnxndgiholurlmrzcf.supabase.co"
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise CloudStorageError(
            "Invalid Supabase project URL"
        )

    if not secret.startswith("sb_secret_"):
        raise CloudStorageError(
            "Supabase secret key is missing or invalid"
        )

    return url, secret


def validate_table(table):

    if table not in TABLE_KEYS:
        raise CloudStorageError(
            "Unsupported cloud table"
        )


def json_safe(value):

    if value is None:
        return None

    if type(value).__name__ in (
        "NAType", "NaTType"
    ):
        return None

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if hasattr(value, "item"):
        return json_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, (str, int, bool)):
        return value

    raise TypeError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


def cloud_request(
    method,
    table,
    params=None,
    payload=None,
    prefer=None
):

    validate_table(table)

    url, secret = get_cloud_config()

    headers = {
        "apikey": secret,
        "Accept": "application/json",
        "Content-Type": "application/json"
    }

    if prefer:
        headers["Prefer"] = prefer

    try:

        response = requests.request(
            method,
            f"{url}/rest/v1/{table}",
            headers=headers,
            params=params,
            json=payload,
            timeout=60,
            allow_redirects=False
        )

    except requests.RequestException:

        raise CloudStorageError(
            f"Cloud connection failed for {table}"
        ) from None

    if not 200 <= response.status_code < 300:

        raise CloudStorageError(
            f"{table}: HTTP {response.status_code}"
        )

    return response


def count_cloud_records(table):

    response = cloud_request(
        "GET",
        table,
        params={
            "select": "*",
            "limit": 1
        },
        prefer="count=exact"
    )

    content_range = response.headers.get(
        "Content-Range", ""
    )

    total = content_range.rsplit("/", 1)[-1]

    if not total.isdigit():
        raise CloudStorageError(
            "Unable to determine exact record count"
        )

    return int(total)


def read_cloud_records(
    table,
    page_size=500
):

    validate_table(table)

    if not 1 <= page_size <= 500:
        raise ValueError(
            "Page size must be between 1 and 500"
        )

    records = []
    offset = 0

    order = ",".join(
        f"{key}.asc"
        for key in TABLE_KEYS[table]
    )

    while True:

        response = cloud_request(
            "GET",
            table,
            params={
                "select": "*",
                "order": order,
                "limit": page_size,
                "offset": offset
            }
        )

        page = response.json()

        if not isinstance(page, list):
            raise CloudStorageError(
                "Unexpected cloud response"
            )

        if not page:
            break

        records.extend(page)

        offset += len(page)

    identities = [
        tuple(row[key] for key in TABLE_KEYS[table])
        for row in records
    ]

    if len(identities) != len(set(identities)):
        raise CloudStorageError(
            "Duplicate records detected during reading"
        )

    return records


def insert_cloud_records(
    table,
    records,
    batch_size=250,
    *,
    confirm_write=False
):

    validate_table(table)

    if confirm_write is not True:
        raise CloudStorageError(
            "Explicit write confirmation required"
        )

    if not 1 <= batch_size <= 500:
        raise ValueError(
            "Invalid batch size"
        )

    records = json_safe(records)

    if not isinstance(records, list):
        raise TypeError("Records must be a list")

    if not records:
        return {
            "submitted": 0,
            "batches": 0
        }

    keys = TABLE_KEYS[table]
    identities = []

    for record in records:

        if not isinstance(record, dict):
            raise TypeError("Invalid record")

        if any(
            key not in record or record[key] is None
            for key in keys
        ):
            raise CloudStorageError(
                "Required identity fields missing"
            )

        identities.append(
            tuple(record[key] for key in keys)
        )

    if len(identities) != len(set(identities)):
        raise CloudStorageError(
            "Duplicate input records detected"
        )

    # Validate JSON before sending anything
    json.dumps(records, allow_nan=False)

    batches = 0

    for start in range(
        0, len(records), batch_size
    ):

        batch = records[start:start + batch_size]

        cloud_request(
            "POST",
            table,
            params={
                "on_conflict": ",".join(keys)
            },
            payload=batch,
            prefer=(
                "resolution=ignore-duplicates,"
                "return=minimal"
            )
        )

        batches += 1

    return {
        "submitted": len(records),
        "batches": batches
    }


def cloud_status():

    return {
        table: count_cloud_records(table)
        for table in TABLE_KEYS
    }
