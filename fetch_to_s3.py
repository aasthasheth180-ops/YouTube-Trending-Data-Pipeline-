import os
import socket
import json
import logging
import time
import uuid
import random
from datetime import datetime, timezone



import boto3
from botocore.exceptions import ClientError
import httplib2
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from snapshot_quality import (
    REGION, read_validated_snapshot, validate_payload, validate_records, window_prefix, window_start,
)



# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

load_dotenv()

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
S3_BUCKET = os.getenv("S3_BUCKET")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

REGION_CODES = list(dict.fromkeys(
    region.strip().upper()
    for region in os.getenv("YOUTUBE_REGIONS", "US,IN,GB,CA").split(",")
))
YOUTUBE_TIMEOUT_SECONDS = 20
QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded", "dailyLimitExceededUnreg"}
RATE_REASONS = {"rateLimitExceeded", "userRateLimitExceeded"}


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def validate_environment():
    """
    Make sure required environment variables exist
    before calling external services.
    """
    missing = []

    if not YOUTUBE_API_KEY:
        missing.append("YOUTUBE_API_KEY")

    if not S3_BUCKET:
        missing.append("S3_BUCKET")

    if not REGION_CODES or any(not REGION.fullmatch(region) for region in REGION_CODES):
        raise ValueError("YOUTUBE_REGIONS must contain two-letter region codes")

    if missing:
        raise ValueError(
            f"Environment configuration failed: "
            f"Missing required variables: {', '.join(missing)}"
        )


# ---------------------------------------------------------
# YOUTUBE EXTRACTION
# ---------------------------------------------------------

def youtube_client():
    return build(
        "youtube", "v3", developerKey=YOUTUBE_API_KEY,
        http=httplib2.Http(timeout=YOUTUBE_TIMEOUT_SECONDS),
        static_discovery=True,
        cache_discovery=False,
    )


def youtube_error_reasons(exc):
    try:
        errors = json.loads(exc.content)["error"]["errors"]
        return {
            entry["reason"] for entry in errors
            if isinstance(entry, dict) and isinstance(entry.get("reason"), str)
        }
    except (ValueError, TypeError, KeyError):
        return set()


def quota_exhausted(exc):
    return isinstance(exc, HttpError) and bool(youtube_error_reasons(exc) & QUOTA_REASONS)


def execute_youtube_request_with_retry(request, operation_name, max_attempts=3, outcome=None):
    """Count retries at the point they are scheduled, including failed requests."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for attempt in range(max_attempts):
        try:
            return request.execute(num_retries=0), attempt
        except (HttpError, TimeoutError, ConnectionError, socket.gaierror,
                httplib2.ServerNotFoundError) as exc:
            if isinstance(exc, HttpError):
                status = int(exc.resp.status)
                reasons = youtube_error_reasons(exc)
                retryable = not quota_exhausted(exc) and (
                    status in {429, 500, 502, 503, 504}
                    or (status == 403 and bool(reasons & RATE_REASONS))
                )
                detail = f"HTTP {status}"
            else:
                retryable = True
                detail = type(exc).__name__

            if not retryable or attempt + 1 == max_attempts:
                exc.retry_count = attempt
                raise

            wait_time = 2 ** attempt + random.uniform(0, 1)
            logger.warning(
                "%s failed with %s. Retrying in %.2fs (next attempt %s/%s)",
                operation_name, detail, wait_time, attempt + 2, max_attempts,
            )
            if outcome is not None:
                outcome["retry_count"] += 1
            time.sleep(wait_time)


def fetch_trending_videos(region_code, *, youtube=None, outcome=None):
    """
    Fetch the current top trending videos for a region.
    """

    logger.info(
        "Fetching trending videos for region=%s",
        region_code,
    )

    youtube = youtube if youtube is not None else youtube_client()

    retry_count = 0
    all_items = []
    page_token = None
    max_pages = 2

    for page_number in range(max_pages):
        request = youtube.videos().list(
            part="snippet,statistics,contentDetails",
            chart="mostPopular",
            regionCode=region_code,
            maxResults=50,
            pageToken=page_token,
        )

        response, page_retry_count = (
            execute_youtube_request_with_retry(
                request=request,
                outcome=outcome,
                operation_name=(
                    f"Trending videos request "
                    f"region={region_code} "
                    f"page={page_number + 1}"
                ),
            )
        )

        retry_count += page_retry_count

        page_items = response.get("items", [])
        if not isinstance(page_items, list):
            raise ValueError("YouTube trending items must be a list")
        all_items.extend(page_items)
        if outcome is not None:
            outcome["records_fetched"] += len(page_items)

        logger.info(
            "Fetched page %s for region=%s with %s videos",
            page_number + 1,
            region_code,
            len(page_items),
        )

        page_token = response.get("nextPageToken")

        if not page_token:
            break

    return all_items, retry_count

def fetch_video_categories(region_code, *, youtube=None, outcome=None):
    """
    Fetch YouTube video category IDs and names for a region.
    """

    logger.info(
        "Fetching video categories for region=%s",
        region_code
    )

    youtube = youtube if youtube is not None else youtube_client()

    request = youtube.videoCategories().list(
        part="snippet",
        regionCode=region_code
    )

    response, _ = execute_youtube_request_with_retry(
        request, f"Video categories region={region_code}", outcome=outcome,
    )

    category_map = {}

    for item in response.get("items", []):
        category_id = item["id"]
        category_name = item["snippet"]["title"]

        category_map[category_id] = category_name

    return category_map

#---------------------------------------------------------

#--------------------------------------------------------
def fetch_channel_data(channel_ids, *, youtube=None, outcome=None):
    """
    Fetch channel-level statistics for a list of channel IDs.
    """

    logger.info(
        "Fetching channel data for %s channels",
        len(channel_ids)
    )

    youtube = youtube if youtube is not None else youtube_client()



    channel_map = {}

    for start in range(0, len(channel_ids), 50):

        batch = channel_ids[start:start + 50]

        logger.info(
            "Fetching channel batch with %s channels",
            len(batch)
        )


        request = youtube.channels().list(
            part="snippet,statistics",
            id=",".join(batch)
        )

        response, _ = execute_youtube_request_with_retry(
            request, f"Channel enrichment batch={start // 50 + 1}", outcome=outcome,
        )


        for item in response.get("items", []):
            channel_id = item["id"]
            snippet = item.get("snippet", {})
            statistics = item.get("statistics", {})

            channel_map[channel_id] = {
                "channel_name": snippet.get("title"),
                "subscriber_count": statistics.get("subscriberCount"),
                "channel_view_count": statistics.get("viewCount"),
                "channel_video_count": statistics.get("videoCount"),
            }

    return channel_map
# ---------------------------------------------------------
# SNAPSHOT ENRICHMENT
# ---------------------------------------------------------

def create_snapshot(items, region_code, category_map, channel_map, *, fetched_at=None):
    """
    Add ingestion metadata and category enrichment
    to every video record.
    """

    fetched_at = fetched_at or datetime.now(timezone.utc)

    snapshot_timestamp = fetched_at.isoformat()

    enriched_items = []

    for rank, item in enumerate(items, start=1):

        if not isinstance(item, dict):
            raise ValueError(f"items[{rank - 1}]: expected an object")
        if not isinstance(item.get("snippet"), dict):
            raise ValueError(f"items[{rank - 1}]: snippet must be an object")
        enriched_item = item.copy()

        category_id = item.get(
            "snippet",
            {}
        ).get("categoryId")

        category_name = category_map.get(
            category_id,
            "Unknown"
        )
        channel_id = item.get(
            "snippet",
            {}
        ).get("channelId")

        channel_data = channel_map.get(
            channel_id,
            {}
        )
        
        enriched_item["category_name"] = category_name
        enriched_item["channel_name"] = (channel_data.get("channel_name"))
        enriched_item["channel_subscriber_count"] = (channel_data.get("subscriber_count"))
        enriched_item["channel_view_count"] = (channel_data.get("channel_view_count"))
        enriched_item["channel_video_count"] = (channel_data.get("channel_video_count"))
        enriched_item["fetch_timestamp"] = snapshot_timestamp
        enriched_item["fetch_date"] = fetched_at.date().isoformat()
        enriched_item["region_code"] = region_code
        enriched_item["trending_rank"] = rank

        enriched_items.append(enriched_item)

    return enriched_items, fetched_at
# ---------------------------------------------------------
# DATA VALIDATION
# ---------------------------------------------------------

def validate_snapshot(records):
    validate_records(records)


def get_collection_window_start_hour(fetched_at):
    return window_start(fetched_at).hour


def build_s3_key(fetched_at, region_code):
    # Every writer uses the same key for a window. Metadata retains capture time.
    timestamp = window_start(fetched_at).strftime("%Y%m%dT%H%M%SZ")
    return f"{window_prefix(fetched_at, region_code)}trending_{timestamp}.json"


def find_snapshot_for_window(fetched_at, region_code, s3):
    prefix = window_prefix(fetched_at, region_code)
    # Include older timestamped objects, including layouts without a window.
    day_prefix = prefix.rsplit("window=", 1)[0]
    paginator = s3.get_paginator("list_objects_v2")
    for candidate_prefix in (prefix, f"{day_prefix}trending_"):
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=candidate_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith(".json"):
                    continue
                payload = read_validated_snapshot(s3, S3_BUCKET, key)
                if payload and window_start(
                    datetime.fromisoformat(payload[0][0]["fetch_timestamp"])
                ) == window_start(fetched_at):
                    return key
    return None


def snapshot_exists_for_window(fetched_at, region_code):
    s3 = boto3.client("s3", region_name=AWS_REGION)
    return find_snapshot_for_window(fetched_at, region_code, s3) is not None


def upload_to_s3(records, fetched_at, region_code, s3):
    key = build_s3_key(fetched_at, region_code)
    payload = {
        "metadata": {
            "schema_version": "1.0",
            "source": "youtube_data_api_v3",
            "region_code": region_code,
            "fetched_at": fetched_at.isoformat(),
            "record_count": len(records),
        },
        "items": records,
    }
    validate_payload(payload, key=key)
    body = json.dumps(payload).encode("utf-8")
    # If the primary object exists but fails validation, preserve it and use
    # one deterministic recovery key. Both paths still use conditional writes.
    for candidate in (key, key.removesuffix(".json") + ".recovery.json"):
        try:
            s3.put_object(
                Bucket=S3_BUCKET, Key=candidate, Body=body,
                ContentType="application/json", IfNoneMatch="*",
            )
        except ClientError as exc:
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status not in {409, 412}:
                raise
            existing = find_snapshot_for_window(fetched_at, region_code, s3)
            if existing:
                return existing, False
            if status == 409 or candidate != key:
                raise
        else:
            return candidate, True


def upload_audit_record(audit_record):

    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION
    )

    ended_at = datetime.fromisoformat(
        audit_record["ended_at"]
    )

    s3_key = (
        f"audit/runs/"
        f"year={ended_at.year}/"
        f"month={ended_at.month:02d}/"
        f"day={ended_at.day:02d}/"
        f"run_{audit_record['run_id']}.json"
    )

    s3.put_object(
        Bucket=S3_BUCKET,
        Key=s3_key,
        Body=json.dumps(audit_record).encode("utf-8"),
        ContentType="application/json"
    )

    logger.info(
        "Audit record uploaded to s3://%s/%s",
        S3_BUCKET,
        s3_key
    )



# ---------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------

def describe_failure(exc):
    # HttpError.__str__ includes the request URL and API key.
    if isinstance(exc, HttpError):
        reasons = youtube_error_reasons(exc)
        known_reasons = sorted(reasons & (QUOTA_REASONS | RATE_REASONS))
        detail = f"YouTube HTTP {exc.resp.status}"
        if known_reasons:
            detail += f" ({', '.join(known_reasons)})"
        return detail
    if isinstance(exc, ClientError):
        return f"S3 request failed ({exc.response['Error']['Code']})"
    if isinstance(exc, ValueError):
        return str(exc)
    return type(exc).__name__


def run_pipeline():
    run_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc)
    target_window = window_start(started_at)
    outcomes = {}
    quota_depleted = False
    error_type = error_message = None
    try:
        validate_environment()
        s3 = boto3.client("s3", region_name=AWS_REGION)
        youtube = None
        for region in REGION_CODES:
            outcome = outcomes[region] = {
                "status": "FAILED", "records_fetched": 0, "records_validated": 0,
                "records_written": 0, "retry_count": 0, "attempted_collection": False,
            }
            stage = "checkpoint"
            try:
                existing = find_snapshot_for_window(target_window, region, s3)
                if existing:
                    outcome.update(status="EXISTING", snapshot_key=existing)
                    continue
                if quota_depleted:
                    outcome.update(error_type="QuotaExhausted", error_message="Collection deferred after quota exhaustion")
                    continue
                stage = "trending"
                fetched_at = datetime.now(timezone.utc)
                if window_start(fetched_at) != target_window:
                    raise ValueError("The run's UTC collection window has closed")
                outcome["attempted_collection"] = True
                if youtube is None:
                    youtube = youtube_client()
                items, _ = fetch_trending_videos(region, youtube=youtube, outcome=outcome)
                stage = "validation"
                # Validate the source shape before reading nested enrichment IDs.
                records, _ = create_snapshot(items, region, {}, {}, fetched_at=fetched_at)
                validate_snapshot(records)
                outcome["records_validated"] = len(records)
                stage = "categories"
                categories = fetch_video_categories(region, youtube=youtube, outcome=outcome)
                channel_ids = sorted({
                    record["snippet"]["channelId"] for record in records
                    if record["snippet"].get("channelId")
                })
                stage = "channels"
                channels = fetch_channel_data(channel_ids, youtube=youtube, outcome=outcome)
                records, _ = create_snapshot(items, region, categories, channels, fetched_at=fetched_at)
                stage = "snapshot_write"
                key, written = upload_to_s3(records, fetched_at, region, s3)
                outcome.update(status="WRITTEN" if written else "EXISTING", snapshot_key=key)
                if written:
                    outcome["records_written"] = len(records)
            except Exception as exc:
                is_quota_error = quota_exhausted(exc)
                quota_depleted |= is_quota_error
                outcome.update(
                    failure_stage=stage,
                    error_type="QuotaExhausted" if is_quota_error else type(exc).__name__,
                    error_message=describe_failure(exc),
                )
                logger.error("Run %s region %s failed at %s: %s", run_id, region, stage, outcome["error_message"])
    except Exception as exc:
        error_type, error_message = type(exc).__name__, describe_failure(exc)
        logger.error("Ingestion setup failed: %s", error_message)

    successful = sum(outcome["status"] != "FAILED" for outcome in outcomes.values())
    expected = len(REGION_CODES)
    status = "FAILED"
    if successful:
        status = "SUCCESS" if successful == expected else "PARTIAL_SUCCESS"
    first_failure = next((outcome for outcome in outcomes.values() if outcome["status"] == "FAILED"), {})
    audit = {
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "window_start": target_window.isoformat(),
        "status": status,
        "error_type": error_type or first_failure.get("error_type"),
        "error_message": error_message or first_failure.get("error_message"),
        "regions_attempted": sum(outcome["attempted_collection"] for outcome in outcomes.values()),
        "regions_succeeded": successful,
        "regions_failed": expected - successful,
        "windows_expected": expected,
        "windows_present": successful,
        "region_outcomes": outcomes,
    }
    for field in ("records_fetched", "records_validated", "records_written", "retry_count"):
        audit[field] = sum(outcome[field] for outcome in outcomes.values())
    try:
        upload_audit_record(audit)
    except Exception as exc:
        raise RuntimeError(
            f"Could not persist audit for run {run_id} ({status}, "
            f"{successful}/{expected} windows present): {describe_failure(exc)}"
        ) from None
    logger.info("Pipeline %s (run %s, %s/%s windows present)", status, run_id, successful, expected)
    return audit


if __name__ == "__main__":
    raise SystemExit(0 if run_pipeline()["status"] == "SUCCESS" else 1)
