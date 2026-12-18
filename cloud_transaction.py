import json
import requests

from cloud_store import get_cloud_config, json_safe


class CloudTransactionError(RuntimeError):
    pass


def execute_prediction_transaction_v3(
    plan,
    *,
    confirm_write=False
):
    """
    Execute a validated prediction write plan through
    the atomic Supabase RPC function.
    """

    if not isinstance(plan, dict):
        raise TypeError("Write plan must be a dictionary.")

    required = {
        "inserts",
        "updates",
        "insert_count",
        "update_count"
    }

    if not required.issubset(plan):
        raise ValueError("Incomplete prediction write plan.")

    inserts = plan["inserts"]
    updates = plan["updates"]

    if not isinstance(inserts, list):
        raise TypeError("Insert payload must be a list.")

    if not isinstance(updates, list):
        raise TypeError("Update payload must be a list.")

    if plan["insert_count"] != len(inserts):
        raise ValueError("Insert count mismatch.")

    if plan["update_count"] != len(updates):
        raise ValueError("Update count mismatch.")

    for records in (inserts, updates):
        identities = set()

        for record in records:

            if not isinstance(record, dict):
                raise TypeError("Invalid transaction record.")

            identity = (
                record["match_id"],
                record["model_version"]
            )

            if identity in identities:
                raise ValueError("Duplicate transaction identity.")

            identities.add(identity)

    insert_ids = {
        (r["match_id"], r["model_version"])
        for r in inserts
    }

    update_ids = {
        (r["match_id"], r["model_version"])
        for r in updates
    }

    if insert_ids & update_ids:
        raise ValueError("Conflicting transaction identities.")

    payload = json_safe({
        "p_inserts": inserts,
        "p_updates": updates
    })

    json.dumps(payload, allow_nan=False)

    if confirm_write is not True:
        return {
            "success": True,
            "dry_run": True,
            "inserted": 0,
            "updated": 0,
            "planned_inserts": len(inserts),
            "planned_updates": len(updates)
        }

    url, secret = get_cloud_config()

    endpoint = (
        url.rstrip("/")
        + "/rest/v1/rpc/"
        + "pitchiq_apply_prediction_writes"
    )

    headers = {
        "apikey": secret,
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    try:
        response = requests.post(
            endpoint,
            headers=headers,
            json=payload,
            timeout=60,
            allow_redirects=False
        )

    except requests.RequestException:
        raise CloudTransactionError(
            "Transaction connection failed. "
            "Verify database state before retrying."
        ) from None

    if not 200 <= response.status_code < 300:
        raise CloudTransactionError(
            f"Cloud transaction returned HTTP "
            f"{response.status_code}."
        )

    try:
        result = response.json()

    except ValueError:
        raise CloudTransactionError(
            "Invalid cloud transaction response. "
            "Verify database state before retrying."
        ) from None

    if not isinstance(result, dict):
        raise CloudTransactionError(
            "Unexpected transaction response."
        )

    if result.get("success") is not True:
        raise CloudTransactionError(
            "Transaction success was not confirmed."
        )

    if (
        result.get("inserted") != len(inserts)
        or result.get("updated") != len(updates)
    ):
        raise CloudTransactionError(
            "Transaction count mismatch. "
            "Verify database state before retrying."
        )

    return {
        "success": True,
        "dry_run": False,
        "inserted": result["inserted"],
        "updated": result["updated"]
    }
