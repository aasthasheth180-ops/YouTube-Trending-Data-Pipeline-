import copy
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import socket
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError
from googleapiclient.errors import HttpError
import httplib2
import pandas as pd

with patch("dotenv.load_dotenv", return_value=False):
    import build_history
    import build_serving_artifacts as serving
    import fetch_to_s3 as ingest
from snapshot_quality import summarize_windows, validate_payload


def setUpModule():
    network_guard = patch("socket.socket.connect", side_effect=AssertionError("Live network is forbidden"))
    network_guard.start()
    unittest.addModuleCleanup(network_guard.stop)


NOW = datetime(2026, 11, 15, 13, tzinfo=timezone.utc)


def http_error(status, reason="backendError"):
    return HttpError(
        httplib2.Response({"status": str(status)}),
        json.dumps({"error": {"errors": [{"reason": reason}]}}).encode(),
        uri="https://example.invalid/?key=do-not-log-this",
    )


def item(number):
    return {
        "id": f"video-{number}",
        "snippet": {"title": f"Title {number}", "channelId": f"channel-{number}", "categoryId": "10"},
        "statistics": {"viewCount": "100"},
    }


def snapshot(region="US", when=NOW, count=1):
    records, _ = ingest.create_snapshot(
        [item(n) for n in range(count)], region, {"10": "Music"}, {}, fetched_at=when,
    )
    return {
        "metadata": {
            "schema_version": "1.0", "source": "youtube_data_api_v3",
            "region_code": region, "fetched_at": when.isoformat(), "record_count": count,
        },
        "items": records,
    }


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.reads = []
        self.writes = []

    def get_paginator(self, operation):
        if operation != "list_objects_v2":
            raise AssertionError(operation)
        return self

    def paginate(self, *, Bucket, Prefix):
        matching = [
            {"Key": key, "ETag": self.etag(key)}
            for key in sorted(self.objects) if key.startswith(Prefix)
        ]
        for index in range(0, len(matching), 2):
            yield {"Contents": matching[index:index + 2]}

    def etag(self, key):
        return sha256(self.objects[key]).hexdigest()

    def get_object(self, *, Bucket, Key):
        self.reads.append(Key)
        return {"Body": BytesIO(self.objects[Key]), "ETag": self.etag(Key)}

    def put_object(self, *, Bucket, Key, Body, ContentType, IfNoneMatch=None):
        if Key.startswith("raw/") and IfNoneMatch != "*":
            raise AssertionError("Raw writes must be conditional")
        if IfNoneMatch == "*" and Key in self.objects:
            raise ClientError({
                "Error": {"Code": "PreconditionFailed"},
                "ResponseMetadata": {"HTTPStatusCode": 412},
            }, "PutObject")
        self.objects[Key] = Body
        self.writes.append(Key)

    def raw_keys(self):
        return {key for key in self.objects if key.startswith("raw/")}

    def add_snapshot(self, region="US", when=NOW, count=1):
        key = ingest.build_s3_key(when, region)
        self.objects[key] = json.dumps(snapshot(region, when, count)).encode()
        return key


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.sleep = self.enterContext(patch.object(ingest.time, "sleep"))
        self.jitter = self.enterContext(patch.object(ingest.random, "uniform", return_value=0.25))

    def test_success(self):
        request = Mock()
        request.execute.return_value = {"items": []}
        self.assertEqual(ingest.execute_youtube_request_with_retry(request, "test"), ({"items": []}, 0))
        request.execute.assert_called_once_with(num_retries=0)
        self.sleep.assert_not_called()

    def test_retryable_http_statuses(self):
        for status in (429, 500, 502, 503, 504):
            with self.subTest(status=status):
                request = Mock()
                request.execute.side_effect = [http_error(status), {"items": []}]
                self.assertEqual(ingest.execute_youtube_request_with_retry(request, "test")[1], 1)
                self.assertEqual(request.execute.call_count, 2)

    def test_retry_exhaustion_and_backoff(self):
        request = Mock()
        request.execute.side_effect = [http_error(503) for _ in range(3)]
        outcome = {"retry_count": 3}
        with self.assertRaises(HttpError) as caught:
            ingest.execute_youtube_request_with_retry(request, "test", outcome=outcome)
        self.assertEqual(caught.exception.retry_count, 2)
        self.assertEqual(outcome["retry_count"], 5)
        self.assertEqual([call.args for call in self.sleep.call_args_list], [(1.25,), (2.25,)])
        self.assertEqual([call.args for call in self.jitter.call_args_list], [(0, 1), (0, 1)])

    def test_permanent_and_quota_errors(self):
        for status, reason, quota in [
            (400, "invalidParameter", False), (403, "forbidden", False),
            (403, "quotaExceeded", True), (403, "dailyLimitExceeded", True),
        ]:
            with self.subTest(reason=reason):
                request = Mock()
                request.execute.side_effect = http_error(status, reason)
                with self.assertRaises(HttpError) as caught:
                    ingest.execute_youtube_request_with_retry(request, "test")
                self.assertEqual(ingest.quota_exhausted(caught.exception), quota)
                self.assertEqual(request.execute.call_count, 1)
                self.assertNotIn("do-not-log-this", ingest.describe_failure(caught.exception))
        self.sleep.assert_not_called()

    def test_malformed_youtube_error_body(self):
        exc = http_error(403)
        exc.content = b'{"error":{"errors":null}}'
        self.assertFalse(ingest.quota_exhausted(exc))

    def test_rate_limit_403_retries(self):
        request = Mock()
        request.execute.side_effect = [http_error(403, "userRateLimitExceeded"), {}]
        self.assertEqual(ingest.execute_youtube_request_with_retry(request, "test"), ({}, 1))

    def test_timeout_and_real_client_transport_configuration(self):
        with (
            patch.object(ingest, "YOUTUBE_API_KEY", "offline"),
            patch.object(ingest.httplib2.Http, "request", side_effect=socket.timeout),
        ):
            client = ingest.youtube_client()
            self.assertEqual(client._http.timeout, ingest.YOUTUBE_TIMEOUT_SECONDS)
            request = client.videos().list(part="snippet", chart="mostPopular", regionCode="US")
            with self.assertRaises(TimeoutError):
                ingest.execute_youtube_request_with_retry(request, "timeout")
        self.assertEqual(self.sleep.call_count, 2)

    def test_accumulates_across_pages_categories_and_batches(self):
        youtube = Mock()
        responses = [
            {"items": [item(n) for n in range(50)], "nextPageToken": "second"},
            {"items": [item(50)]},
            {"items": [{"id": "10", "snippet": {"title": "Music"}}]},
            {"items": [{"id": "channel-0", "snippet": {"title": "First"}}]},
            {"items": [{"id": "channel-50", "snippet": {"title": "Last"}}]},
        ]
        requests = []
        for response in responses:
            request = Mock()
            request.execute.side_effect = [http_error(503), response]
            requests.append(request)
        youtube.videos.return_value.list.side_effect = requests[:2]
        youtube.videoCategories.return_value.list.return_value = requests[2]
        youtube.channels.return_value.list.side_effect = requests[3:]
        outcome = {"retry_count": 0, "records_fetched": 0}
        items, retries = ingest.fetch_trending_videos("US", youtube=youtube, outcome=outcome)
        categories = ingest.fetch_video_categories("US", youtube=youtube, outcome=outcome)
        channels = ingest.fetch_channel_data(
            [row["snippet"]["channelId"] for row in items], youtube=youtube, outcome=outcome,
        )
        self.assertEqual(retries, 2)
        self.assertEqual(outcome, {"retry_count": 5, "records_fetched": 51})
        self.assertEqual(categories, {"10": "Music"})
        self.assertEqual(channels["channel-50"]["channel_name"], "Last")
        self.assertEqual(youtube.videos.return_value.list.call_args.kwargs["pageToken"], "second")
        batches = youtube.channels.return_value.list.call_args_list
        self.assertEqual([len(call.kwargs["id"].split(",")) for call in batches], [50, 1])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.s3 = MemoryS3()
        self.youtube = Mock()
        self.trending = self.youtube.videos.return_value.list
        self.youtube.videoCategories.return_value.list.return_value.execute.return_value = {"items": []}
        self.youtube.channels.return_value.list.return_value.execute.return_value = {"items": []}
        clock = Mock(wraps=datetime)
        clock.now.return_value = NOW
        self.enterContext(patch.multiple(
            ingest, REGION_CODES=["US", "CA"], S3_BUCKET="offline", YOUTUBE_API_KEY="offline", datetime=clock,
        ))
        self.enterContext(patch.object(ingest.boto3, "client", return_value=self.s3))
        self.enterContext(patch.object(ingest.time, "sleep"))
        self.enterContext(patch.object(ingest, "youtube_client", return_value=self.youtube))
        self.region_errors = {}

        def list_trending(**params):
            request = Mock()
            error = self.region_errors.get(params["regionCode"])
            sequence = [*error] if error else []
            request.execute.side_effect = [*sequence, {"items": [item(1)]}]
            return request

        self.trending.side_effect = list_trending

    def test_key_and_window_boundaries(self):
        self.assertEqual([ingest.get_collection_window_start_hour(NOW.replace(hour=h)) for h in (0, 5, 6, 11, 12, 17, 18, 23)],
                         [0, 0, 6, 6, 12, 12, 18, 18])
        self.assertEqual(
            ingest.build_s3_key(NOW, "US"),
            "raw/trending/year=2026/month=11/day=15/region=US/window=12/trending_20261115T120000Z.json",
        )

    def test_all_regions_success_and_noop_rerun(self):
        self.assertFalse(ingest.snapshot_exists_for_window(NOW, "US"))
        first = ingest.run_pipeline()
        self.assertEqual(first["status"], "SUCCESS")
        self.assertEqual([first[k] for k in ("records_fetched", "records_validated", "records_written")], [2, 2, 2])
        self.assertEqual(first["region_outcomes"]["CA"]["status"], "WRITTEN")
        self.assertTrue(ingest.snapshot_exists_for_window(NOW, "US"))
        before = self.s3.raw_keys()
        second = ingest.run_pipeline()
        self.assertEqual(second["status"], "SUCCESS")
        self.assertEqual(second["windows_present"], 2)
        self.assertEqual(second["regions_attempted"], 0)
        self.assertEqual(self.trending.call_count, 2)
        self.assertEqual(self.s3.raw_keys(), before)
        self.assertEqual(len([key for key in self.s3.objects if key.startswith("audit/runs/")]), 2)

    def test_partial_failure_and_recovery(self):
        self.region_errors["US"] = [http_error(503) for _ in range(3)]
        first = ingest.run_pipeline()
        self.assertEqual(first["status"], "PARTIAL_SUCCESS")
        self.assertEqual((first["regions_succeeded"], first["regions_failed"], first["retry_count"]), (1, 1, 2))
        self.assertEqual(first["region_outcomes"]["US"]["error_message"], "YouTube HTTP 503")
        self.assertEqual(first["region_outcomes"]["CA"]["records_written"], 1)
        self.region_errors["US"] = [http_error(429)]
        recovered = ingest.run_pipeline()
        self.assertEqual(recovered["status"], "SUCCESS")
        self.assertEqual(recovered["retry_count"], 1)
        self.assertEqual(recovered["region_outcomes"]["CA"]["status"], "EXISTING")
        self.assertEqual(recovered["records_written"], 1)
        self.assertEqual(len(self.s3.raw_keys()), 2)
        self.assertEqual(self.trending.call_count, 3)

    def test_quota_defers_missing_regions_but_preserves_checkpoints(self):
        self.s3.add_snapshot("CA")
        self.region_errors["US"] = [http_error(403, "quotaExceeded")]
        with patch.object(ingest, "REGION_CODES", ["US", "GB", "CA"]):
            audit = ingest.run_pipeline()
        self.assertEqual(audit["status"], "PARTIAL_SUCCESS")
        self.assertEqual(audit["region_outcomes"]["GB"]["error_type"], "QuotaExhausted")
        self.assertEqual(audit["region_outcomes"]["CA"]["status"], "EXISTING")
        self.assertEqual(audit["retry_count"], 0)
        self.assertEqual(self.trending.call_count, 1)
        self.assertNotIn("do-not-log-this", json.dumps(audit))

    def test_failed_run_can_resume(self):
        self.region_errors = {region: [http_error(403, "forbidden")] for region in ("US", "CA")}
        audit = ingest.run_pipeline()
        self.assertEqual(audit["status"], "FAILED")
        self.assertEqual(audit["regions_attempted"], 2)
        self.assertEqual(audit["windows_present"], 0)
        self.assertFalse(self.s3.raw_keys())
        self.region_errors.clear()
        self.assertEqual(ingest.run_pipeline()["status"], "SUCCESS")
        self.assertEqual(len(self.s3.raw_keys()), 2)

    def test_category_and_channel_failures_are_audited_by_stage(self):
        categories = self.youtube.videoCategories.return_value.list
        channels = self.youtube.channels.return_value.list
        denied = Mock()
        denied.execute.side_effect = http_error(403, "forbidden")
        categories.side_effect = [denied, categories.return_value, categories.return_value]
        channels.side_effect = [denied, channels.return_value]
        with patch.object(ingest, "REGION_CODES", ["US", "CA", "GB"]):
            audit = ingest.run_pipeline()
        self.assertEqual(audit["status"], "PARTIAL_SUCCESS")
        self.assertEqual(audit["regions_failed"], 2)
        self.assertEqual(audit["region_outcomes"]["US"]["failure_stage"], "categories")
        self.assertEqual(audit["region_outcomes"]["CA"]["failure_stage"], "channels")
        self.assertEqual(audit["region_outcomes"]["GB"]["status"], "WRITTEN")
        self.assertEqual([audit[k] for k in ("records_fetched", "records_validated", "records_written")], [3, 3, 1])

    def test_s3_list_and_read_failures_do_not_trigger_refetch(self):
        key = self.s3.add_snapshot("CA")
        denied = ClientError({"Error": {"Code": "AccessDenied"}}, "S3")
        paginate, get_object = self.s3.paginate, self.s3.get_object

        def list_objects(**params):
            if "/region=US/" in params["Prefix"]:
                raise denied
            return paginate(**params)

        def read_object(**params):
            if params["Key"] == key:
                raise denied
            return get_object(**params)

        with (
            patch.object(ingest, "REGION_CODES", ["US", "CA", "GB"]),
            patch.object(self.s3, "paginate", side_effect=list_objects),
            patch.object(self.s3, "get_object", side_effect=read_object),
        ):
            audit = ingest.run_pipeline()
        self.assertEqual(audit["status"], "PARTIAL_SUCCESS")
        self.assertEqual(audit["regions_attempted"], 1)
        for region in ("US", "CA"):
            self.assertEqual(audit["region_outcomes"][region]["failure_stage"], "checkpoint")
        self.assertEqual(self.trending.call_args.kwargs["regionCode"], "GB")

    def test_snapshot_write_failure_recovers_on_rerun(self):
        put_object = self.s3.put_object

        def write_object(**params):
            if params["Key"].startswith("raw/") and "/region=US/" in params["Key"]:
                raise ClientError({"Error": {"Code": "AccessDenied"}}, "PutObject")
            return put_object(**params)

        with patch.object(self.s3, "put_object", side_effect=write_object):
            first = ingest.run_pipeline()
        self.assertEqual(first["status"], "PARTIAL_SUCCESS")
        failed = first["region_outcomes"]["US"]
        self.assertEqual(failed["failure_stage"], "snapshot_write")
        self.assertEqual((failed["records_validated"], failed["records_written"]), (1, 0))
        second = ingest.run_pipeline()
        self.assertEqual(second["status"], "SUCCESS")
        self.assertEqual(second["region_outcomes"]["CA"]["status"], "EXISTING")
        self.assertEqual(len(self.s3.raw_keys()), 2)

    def test_audit_write_failure_fails_run_and_preserves_checkpoints(self):
        put_object = self.s3.put_object

        def write_object(**params):
            if params["Key"].startswith("audit/runs/"):
                raise ClientError({"Error": {"Code": "AccessDenied"}}, "PutObject")
            return put_object(**params)

        with patch.object(self.s3, "put_object", side_effect=write_object):
            with self.assertRaisesRegex(RuntimeError, r"Could not persist audit.*2/2 windows present"):
                ingest.run_pipeline()
        self.assertEqual(len(self.s3.raw_keys()), 2)
        self.assertEqual(ingest.run_pipeline()["records_written"], 0)
        self.assertEqual(self.trending.call_count, 2)

    def test_interruption_after_first_market_resumes_without_audit(self):
        request_factory = self.trending.side_effect

        def interrupt(**params):
            if params["regionCode"] == "CA":
                raise KeyboardInterrupt
            return request_factory(**params)

        self.trending.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            ingest.run_pipeline()
        self.trending.side_effect = request_factory
        self.assertEqual(set(self.s3.objects), {ingest.build_s3_key(NOW, "US")})
        audit = ingest.run_pipeline()
        self.assertEqual(audit["status"], "SUCCESS")
        self.assertEqual(audit["region_outcomes"]["US"]["status"], "EXISTING")
        self.assertEqual(audit["region_outcomes"]["CA"]["status"], "WRITTEN")

    def test_concurrent_write_keeps_first_copy(self):
        original = snapshot()["items"]
        key, written = ingest.upload_to_s3(original, NOW, "US", self.s3)
        later = NOW + timedelta(minutes=5)
        contender = snapshot(when=later, count=2)["items"]
        self.assertTrue(written)
        self.assertEqual(ingest.upload_to_s3(contender, later, "US", self.s3), (key, False))
        self.assertEqual(json.loads(self.s3.objects[key])["items"], original)

    def test_corrupt_current_window_recovery_preserves_original(self):
        corrupt = ingest.build_s3_key(NOW, "US")
        self.s3.objects[corrupt] = b"{"
        first = ingest.run_pipeline()
        self.assertEqual(first["status"], "SUCCESS")
        recovery = first["region_outcomes"]["US"]["snapshot_key"]
        self.assertTrue(recovery.endswith(".recovery.json"))
        self.assertEqual(self.s3.objects[corrupt], b"{")
        self.assertEqual(ingest.run_pipeline()["region_outcomes"]["US"]["snapshot_key"], recovery)
        self.assertEqual(self.trending.call_count, 2)
        self.assertEqual(len(self.s3.raw_keys()), 3)

    def test_exhausted_second_page_keeps_first_page_counts(self):
        first = Mock()
        first.execute.side_effect = [http_error(429), {"items": [item(1)], "nextPageToken": "next"}]
        second = Mock()
        second.execute.side_effect = [http_error(503) for _ in range(3)]
        self.trending.side_effect = [first, second]
        with patch.object(ingest, "REGION_CODES", ["US"]):
            audit = ingest.run_pipeline()
        self.assertEqual(audit["status"], "FAILED")
        self.assertEqual(audit["retry_count"], 3)
        self.assertEqual(audit["records_fetched"], 1)
        self.assertEqual(audit["records_validated"], 0)
        self.assertFalse(self.s3.raw_keys())

    def test_legacy_checkpoint_and_short_snapshot(self):
        key = ingest.build_s3_key(NOW, "US").replace("window=12/", "").replace("120000Z", "130000Z")
        payload = snapshot(count=98)
        del payload["metadata"]["schema_version"]
        self.s3.objects[key] = json.dumps(payload).encode()
        self.assertTrue(ingest.snapshot_exists_for_window(NOW, "US"))
        self.assertFalse(ingest.snapshot_exists_for_window(NOW + timedelta(hours=6), "US"))
        self.assertEqual(ingest.run_pipeline()["region_outcomes"]["US"]["snapshot_key"], key)

    def test_invalid_fetched_records_are_counted_but_unwritten(self):
        self.youtube.videos.return_value.list.side_effect = None
        self.youtube.videos.return_value.list.return_value.execute.return_value = {
            "items": [item(1), item(1)],
        }
        audit = ingest.run_pipeline()
        self.assertEqual(audit["status"], "FAILED")
        self.assertEqual([audit[k] for k in ("records_fetched", "records_validated", "records_written")], [4, 0, 0])
        self.assertIn("duplicate video ID", audit["region_outcomes"]["US"]["error_message"])
        self.assertFalse(self.s3.raw_keys())


class HistoryAndServingTests(unittest.TestCase):
    def setUp(self):
        self.s3 = MemoryS3()
        self.enterContext(patch.object(build_history, "S3_BUCKET", "offline"))
        self.enterContext(patch.object(serving, "S3_BUCKET", "offline"))

    def test_snapshot_contract(self):
        valid = snapshot()
        self.assertEqual(validate_payload(valid, key=ingest.build_s3_key(NOW, "US")), "1.0")
        for field, value, message in [
            ("id", None, "id must"), ("snippet", [], "snippet must"), ("statistics", [], "statistics must"),
            ("statistics", {"viewCount": -1}, "statistics.viewCount"),
            ("fetch_date", "2020-01-01", "fetch_date"), ("fetch_timestamp", "bad", "ISO timestamp"),
            ("region_code", "us", "region_code"), ("trending_rank", True, "trending_rank"),
        ]:
            with self.subTest(field=field):
                invalid = copy.deepcopy(valid)
                invalid["items"][0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_payload(invalid)
        invalid = copy.deepcopy(valid)
        del invalid["items"][0]["statistics"]
        with self.assertRaisesRegex(ValueError, r"items\[0\].*statistics"):
            validate_payload(invalid)
        for payload, error in [
            ([], "snapshot must"), ({"items": []}, "nonempty"),
            (dict(valid, metadata=None), "metadata must"),
            (dict(valid, metadata=dict(valid["metadata"], record_count=2)), "record_count"),
            (dict(valid, items=[*valid["items"], *valid["items"]]), "duplicate video ID"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                validate_payload(payload)
        with self.assertRaisesRegex(ValueError, "S3 key disagrees"):
            validate_payload(valid, key=ingest.build_s3_key(NOW, "CA"))

    def test_quarantine_preserves_source_and_keeps_freshness_on_complete_windows(self):
        first = NOW - timedelta(hours=6)
        self.s3.add_snapshot("US", first, 98)
        self.s3.add_snapshot("CA", first, 99)
        corrupt = ingest.build_s3_key(NOW, "CA")
        self.s3.objects[corrupt] = b'{"items":'
        self.s3.add_snapshot("US", NOW, 98)
        rows = build_history.combine_historical_snapshots(s3=self.s3)
        self.assertEqual(len(rows), 295)
        diagnostic_keys = [key for key in self.s3.objects if key.startswith("audit/quarantine/")]
        self.assertEqual(len(diagnostic_keys), 1)
        diagnostic = json.loads(self.s3.objects[diagnostic_keys[0]])
        self.assertEqual(diagnostic["source_key"], corrupt)
        self.assertIn("Invalid JSON at line 1", diagnostic["reason"])
        self.assertIn("observed_at", diagnostic)
        self.assertEqual(self.s3.objects[corrupt], b'{"items":')
        raw = pd.DataFrame(rows)
        intel = serving.prepare_historical_intelligence(raw)
        with patch.dict(serving.os.environ, {"YOUTUBE_REGIONS": "US,CA"}), patch.object(serving, "upload_json_to_s3") as upload:
            serving.build_data_health_artifact(raw, intel, now=NOW)
        health, key = upload.call_args.args
        self.assertEqual(key, serving.DATA_HEALTH_KEY)
        self.assertEqual(pd.Timestamp(health["latest_complete_at"]), pd.Timestamp(first))
        self.assertEqual((health["windows_expected"], health["windows_present"]), (4, 3))
        self.assertEqual(health["latest_snapshot_records"], {"US": 98})
        self.assertEqual(health["snapshots_below_target"], 3)
        self.assertEqual([entry["region_code"] for entry in health["missing_windows"]], ["CA"])

    def test_valid_short_snapshots_count_as_present(self):
        for count in range(95, 100):
            self.s3.add_snapshot(when=NOW + timedelta(hours=6 * (count - 95)), count=count)
        rows = build_history.combine_historical_snapshots(s3=self.s3)
        observations = {
            (datetime.fromisoformat(row["fetch_timestamp"]), row["region_code"]) for row in rows
        }
        quality = summarize_windows(observations, {"US"}, NOW, NOW + timedelta(hours=24))
        self.assertEqual(len(rows), sum(range(95, 100)))
        self.assertEqual((quality["windows_expected"], quality["windows_present"]), (5, 5))
        self.assertEqual(quality["missing_windows"], [])

    def test_gap_range_detects_leading_and_trailing_missing_windows(self):
        first, last = NOW - timedelta(hours=6), NOW + timedelta(hours=6)
        result = summarize_windows([(NOW, "US"), (NOW, "CA")], {"US", "CA"}, first, last)
        self.assertEqual((result["windows_expected"], result["windows_present"]), (6, 2))
        self.assertEqual(len(result["missing_windows"]), 4)
        self.assertEqual(result["missing_windows"][0]["window_start"], "2026-11-15T06:00:00+00:00")
        self.assertEqual(result["missing_windows"][-1]["window_start"], "2026-11-15T18:00:00+00:00")

    def test_incremental_cache_changed_objects_and_full_rebuild(self):
        first = self.s3.add_snapshot()
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "history.sqlite"
            initial = build_history.combine_historical_snapshots(s3=self.s3, cache_path=cache)
            self.assertEqual(len(initial), 1)
            self.assertEqual(self.s3.reads, [first])
            self.s3.reads.clear()
            second = self.s3.add_snapshot("CA")
            incremental = build_history.combine_historical_snapshots(s3=self.s3, cache_path=cache)
            self.assertEqual(self.s3.reads, [second])
            self.assertEqual(len(incremental), 2)
            self.s3.reads.clear()
            self.s3.add_snapshot(count=2)
            updated = build_history.combine_historical_snapshots(s3=self.s3, cache_path=cache)
            self.assertEqual(self.s3.reads, [first])
            self.assertEqual(len(updated), 3)
            self.s3.reads.clear()
            self.assertEqual(build_history.combine_historical_snapshots(s3=self.s3, cache_path=cache), updated)
            self.assertEqual(self.s3.reads, [])
            self.assertEqual(build_history.combine_historical_snapshots(s3=self.s3), updated)
            self.assertEqual(set(self.s3.reads), {first, second})

    def test_corrupt_cache_fails_and_uncached_rebuild_uses_source(self):
        key = self.s3.add_snapshot()
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "history.sqlite"
            cache.write_bytes(b"corrupt sqlite database")
            with self.assertRaises(sqlite3.DatabaseError):
                build_history.combine_historical_snapshots(s3=self.s3, cache_path=cache)
            self.assertEqual(self.s3.reads, [])
            rows = build_history.combine_historical_snapshots(s3=self.s3)
            self.assertEqual(self.s3.reads, [key])
            self.assertEqual([row["id"] for row in rows], ["video-0"])
            self.assertEqual(cache.read_bytes(), b"corrupt sqlite database")

    def test_derived_observations_and_lifecycle_rerun(self):
        key = self.s3.add_snapshot()
        self.s3.objects[key.replace("120000Z", "130000Z")] = self.s3.objects[key]
        self.s3.add_snapshot(when=NOW - timedelta(hours=6))
        raw = pd.DataFrame(build_history.combine_historical_snapshots(s3=self.s3))
        self.assertEqual(len(raw), 2)
        intel = serving.prepare_historical_intelligence(raw)
        key = serving.LIFECYCLE_HISTORY_KEY
        with patch.object(serving.boto3, "client", return_value=self.s3):
            serving.build_lifecycle_history_artifact(raw, intel)
            first = self.s3.objects[key]
            serving.build_lifecycle_history_artifact(raw, intel)
        self.assertEqual(self.s3.objects[key], first)
        self.assertEqual(self.s3.writes.count(key), 2)
        artifact = json.loads(self.s3.objects[key])
        self.assertEqual(len(artifact["rows"]), 1)
        self.assertEqual(pd.Timestamp(artifact["rows"][0]["fetch_timestamp"]), pd.Timestamp(NOW))
        self.assertEqual(set(artifact["rows"][0]), {
            "id", "region_code", "fetch_date", "fetch_timestamp", "video_title",
            "category_name", "trending_rank", "view_count",
        })

    def test_serving_build_emits_six_artifacts_from_one_history_load(self):
        for day in range(3):
            self.s3.add_snapshot(when=NOW - timedelta(days=day), count=3)
        raw = pd.DataFrame(build_history.combine_historical_snapshots(s3=self.s3))
        with ExitStack() as stack:
            load = stack.enter_context(patch.object(serving, "load_raw_history", return_value=raw))
            score = stack.enter_context(patch.object(serving, "add_prediction_results", wraps=serving.add_prediction_results))
            upload = stack.enter_context(patch.object(serving, "upload_json_to_s3"))
            serving.main(cache_path="example.sqlite")
        load.assert_called_once_with(cache_path="example.sqlite")
        self.assertEqual(score.call_count, 1)
        artifacts = {key: data for call in upload.call_args_list for data, key in [call.args]}
        self.assertEqual(set(artifacts), {
            serving.AI_FACT_PACKAGE_KEY, serving.CURRENT_PREDICTIONS_KEY, serving.LATEST_VIDEO_STATE_KEY,
            serving.LIFECYCLE_HISTORY_KEY, serving.CONTENT_REGIONS_KEY, serving.DATA_HEALTH_KEY,
        })
        self.assertEqual(set(artifacts[serving.CURRENT_PREDICTIONS_KEY]), {"prediction_date", "rows"})
        scored = artifacts[serving.CURRENT_PREDICTIONS_KEY]["rows"]
        self.assertEqual(len(scored), 3)
        self.assertTrue(all(0 <= row["still_trending_tomorrow_probability"] <= 1 for row in scored))
        self.assertEqual(set(artifacts[serving.LATEST_VIDEO_STATE_KEY]), {"rows"})
        self.assertEqual(set(artifacts[serving.CONTENT_REGIONS_KEY]), {"rows"})
        self.assertIn("lifecycle_rows", artifacts[serving.DATA_HEALTH_KEY])


if __name__ == "__main__":
    unittest.main()
