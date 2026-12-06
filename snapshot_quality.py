"""Raw snapshot contract and UTC collection-window calculations."""

from datetime import datetime, timedelta, timezone
from contextlib import closing
from hashlib import sha256
import json
import logging
import re

from botocore.exceptions import BotoCoreError, ClientError


REGION = re.compile(r"[A-Z]{2}")
TARGET_RECORD_COUNT = 100


def utc_timestamp(value):
    if not isinstance(value, str):
        raise ValueError("expected an ISO timestamp string")
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError("invalid ISO timestamp") from None
    if timestamp.utcoffset() is None:
        raise ValueError("timestamp must include a UTC offset")
    return timestamp.astimezone(timezone.utc)


def window_start(timestamp):
    timestamp = timestamp.astimezone(timezone.utc)
    return timestamp.replace(hour=timestamp.hour // 6 * 6, minute=0, second=0, microsecond=0)


def window_prefix(timestamp, region):
    start = window_start(timestamp)
    return f"raw/trending/{start:year=%Y/month=%m/day=%d}/region={region}/window={start:%H}/"


def validate_records(records):
    if not isinstance(records, list) or not records:
        raise ValueError("items must be a nonempty list")
    ids = set()
    ranks = set()
    snapshot = None
    for index, record in enumerate(records):
        try:
            if not isinstance(record, dict):
                raise ValueError("expected an object")
            video_id = record.get("id")
            if not isinstance(video_id, str) or not video_id.strip():
                raise ValueError("id must be a nonempty string")
            if video_id in ids:
                raise ValueError("duplicate video ID")
            for field in ("snippet", "statistics"):
                if not isinstance(record.get(field), dict):
                    raise ValueError(f"{field} must be an object")
            for field in ("channelId", "title", "categoryId", "publishedAt"):
                value = record["snippet"].get(field)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"snippet.{field} must be a string")
            for field in ("viewCount", "likeCount", "commentCount"):
                value = record["statistics"].get(field)
                if value is not None and not (
                    (type(value) is int and value >= 0)
                    or (isinstance(value, str) and re.fullmatch(r"[0-9]+", value))
                ):
                    raise ValueError(f"statistics.{field} must be a nonnegative integer")
            timestamp = utc_timestamp(record.get("fetch_timestamp"))
            if record.get("fetch_date") != timestamp.date().isoformat():
                raise ValueError("fetch_date must match the UTC fetch_timestamp date")
            region = record.get("region_code")
            if not isinstance(region, str) or not REGION.fullmatch(region):
                raise ValueError("region_code must be a two-letter uppercase code")
            rank = record.get("trending_rank")
            if type(rank) is not int or rank < 1 or rank in ranks:
                raise ValueError("trending_rank must be a unique positive integer")
            if snapshot is not None and snapshot != (timestamp, region):
                raise ValueError("fetch_timestamp and region_code must agree across items")
            snapshot = timestamp, region
            ids.add(video_id)
            ranks.add(rank)
        except ValueError as exc:
            raise ValueError(f"items[{index}]: {exc}") from None
    return snapshot


def validate_payload(payload, *, key=None, allow_legacy=False):
    if not isinstance(payload, dict):
        raise ValueError("snapshot must be an object")
    items = payload.get("items")
    timestamp, region = validate_records(items)
    metadata = payload.get("metadata")
    if "metadata" not in payload and allow_legacy:
        version = "legacy"
    else:
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        version = metadata.get("schema_version", "legacy" if allow_legacy else None)
        if version != "1.0" and not (allow_legacy and "schema_version" not in metadata):
            raise ValueError("metadata.schema_version must be 1.0")
        if metadata.get("source") != "youtube_data_api_v3":
            raise ValueError("metadata.source must identify YouTube Data API v3")
        if metadata.get("region_code") != region:
            raise ValueError("metadata.region_code disagrees with items")
        if utc_timestamp(metadata.get("fetched_at")) != timestamp:
            raise ValueError("metadata.fetched_at disagrees with items")
        if type(metadata.get("record_count")) is not int or metadata["record_count"] != len(items):
            raise ValueError("metadata.record_count disagrees with items")
    if key and not key.startswith(window_prefix(timestamp, region)):
        # Historical keys used the date and region partitions without a window.
        legacy_path = window_prefix(timestamp, region).rsplit("window=", 1)[0]
        if not (allow_legacy and key.startswith(f"{legacy_path}trending_")):
            raise ValueError("S3 key disagrees with the snapshot date, region, or window")
    return version


def read_validated_snapshot(s3, bucket, key, *, identity=None):
    """Return validated rows or record a quarantine diagnostic for an unusable object."""
    response = s3.get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as stream:
        body = stream.read()
    try:
        payload = json.loads(body)
        version = validate_payload(payload, key=key, allow_legacy=True)
    except (ValueError, RecursionError) as exc:
        # Avoid copying raw payloads or arbitrary exception messages into diagnostics.
        if isinstance(exc, json.JSONDecodeError):
            reason = f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        elif isinstance(exc, UnicodeDecodeError):
            reason = f"Invalid JSON encoding at byte {exc.start}"
        else:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        diagnostic = {
            "source_key": key,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
        }
        logging.getLogger(__name__).warning("Quarantined %s: %s", key, reason)
        digest = sha256(f"{key}:{response.get('ETag') or identity or ''}".encode()).hexdigest()
        try:
            s3.put_object(
                Bucket=bucket, Key=f"audit/quarantine/snapshot_{digest}.json",
                Body=json.dumps(diagnostic).encode(), ContentType="application/json",
            )
        except (ClientError, BotoCoreError):
            logging.getLogger(__name__).warning("Could not persist quarantine diagnostic for %s", key)
        return None
    # Return validation results only for the same object version the caller listed.
    return payload["items"], version, response.get("ETag")


def summarize_windows(observations, regions, start, end):
    """Reconcile validated observations over an inclusive UTC window range."""
    start, end = window_start(start), window_start(end)
    if end < start:
        raise ValueError("end must be on or after start")
    regions = set(regions)
    present = {}
    for timestamp, region in observations:
        window = window_start(timestamp)
        if region in regions and start <= window <= end:
            markets = present.setdefault(window, {})
            markets[region] = max(timestamp, markets.get(region, timestamp))
    missing = []
    latest_complete = None
    window = start
    while window <= end:
        markets = present.get(window, {})
        if regions and regions.issubset(markets):
            latest_complete = max(markets.values())
        missing.extend(
            {"window_start": window.isoformat(), "region_code": region}
            for region in sorted(regions - markets.keys())
        )
        window += timedelta(hours=6)
    return {
        "windows_expected": ((end - start) // timedelta(hours=6) + 1) * len(regions),
        "windows_present": sum(map(len, present.values())),
        "missing_windows": missing,
        "latest_complete_at": latest_complete.isoformat() if latest_complete else None,
        "latest_present_regions": sorted(present.get(max(present), {})) if present else [],
    }
