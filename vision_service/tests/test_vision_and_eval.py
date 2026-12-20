import json
from pathlib import Path

import cv2
import httpx
import numpy as np

from vision_service.annotator import AnnotatedVideoWriter, FrameAnnotator
from vision_service.capture import StreamCapture
from vision_service.predictors import (
    SpotZone,
    VehicleDetection,
    ZoneIoUMatcher,
    compute_overlap_score,
)
from vision_service.spot_helpers import (
    extract_spots_from_mask,
    load_spot_zones,
    persist_spots,
    push_spots_to_backend,
)


# Check that a box covering the whole spot can have different IoU and coverage scores.
def test_compute_overlap_score_iou_and_spot_cover():
    spot_poly = [[0, 0], [100, 0], [100, 100], [0, 100]]
    assert compute_overlap_score(spot_poly, (0, 0, 100, 100), mode="iou") == 1.0
    assert compute_overlap_score(spot_poly, (200, 200, 300, 300), mode="iou") == 0.0
    assert compute_overlap_score(spot_poly, (0, 0, 200, 100), mode="spot_cover") == 1.0
    assert compute_overlap_score(spot_poly, (0, 0, 200, 100), mode="iou") == 0.5


# Check that strong overlap marks a spot occupied and a small overlap leaves it vacant.
def test_zone_iou_matcher_occupied_and_vacant_r2():
    spots = [
        SpotZone(spot_id="P-01", polygon=[[10, 10], [110, 10], [110, 110], [10, 110]]),
        SpotZone(spot_id="P-02", polygon=[[200, 10], [300, 10], [300, 110], [200, 110]]),
    ]
    vehicles = [
        VehicleDetection(bbox=(15, 15, 105, 105), confidence=0.91, class_id=2, class_name="car"),
        VehicleDetection(bbox=(295, 10, 380, 110), confidence=0.88, class_id=2, class_name="car"),
    ]

    preds = ZoneIoUMatcher(iou_threshold=0.25).match(spots, vehicles)
    by_id = {p.spot_id: p for p in preds}

    assert by_id["P-01"].state == "occupied"
    assert by_id["P-01"].overlap_score > 0.7
    assert by_id["P-02"].state == "vacant"
    assert by_id["P-02"].overlap_score < 0.25


# Check that a drawn frame keeps its size and can be exported to an MP4.
def test_frame_annotator_and_mp4_writer_r3(tmp_path: Path):
    frame = np.zeros((160, 320, 3), dtype=np.uint8)
    spots = [
        SpotZone(spot_id="P-01", polygon=[[20, 70], [120, 70], [120, 140], [20, 140]]),
        SpotZone(spot_id="P-02", polygon=[[150, 70], [250, 70], [250, 140], [150, 140]]),
    ]
    annotator = FrameAnnotator()
    out = annotator.annotate(frame, spots, {"P-01": "occupied", "P-02": "vacant"})
    assert out.shape == frame.shape

    mp4_path = tmp_path / "annotated.mp4"
    writer = AnnotatedVideoWriter(mp4_path, fps=5.0)
    writer.write(out)
    writer.write(out)
    writer.close()
    assert mp4_path.is_file() and mp4_path.stat().st_size > 0


# Check that spot edits can be saved locally and sent through the backend API.
def test_spot_helpers_auto_save_and_backend_sync_r1(tmp_path: Path):
    spots = [
        {"spot_id": "P-01", "polygon": [[10, 10], [60, 10], [60, 60], [10, 60]]},
        {"spot_id": "P-02", "polygon": [[80, 10], [130, 10], [130, 60], [80, 60]]},
    ]
    spots_path, mask_path, synced = persist_spots(
        spots=spots,
        out_dir=tmp_path,
        frame_width=200,
        frame_height=100,
        auto_push=False,
    )
    assert synced is False
    assert spots_path.is_file()
    assert mask_path.is_file()
    loaded = json.loads(spots_path.read_text(encoding="utf-8"))
    assert len(loaded["spots"]) == 2

    extracted, w, h = extract_spots_from_mask(mask_path)
    assert (w, h) == (200, 100)
    assert [s["spot_id"] for s in extracted] == ["P-01", "P-02"]

    calls: list[tuple[str, str]] = []

    # Stand in for the backend and check that the spot update includes the login token.
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/auth/login":
            return httpx.Response(200, json={"access_token": "tok123", "token_type": "bearer", "username": "admin", "role": "admin"})
        if request.url.path == "/api/spots":
            assert request.headers.get("Authorization") == "Bearer tok123"
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    assert push_spots_to_backend(spots, "http://backend:8000", "admin", "secret", http_client=mock_client) is True
    assert calls == [("POST", "/auth/login"), ("PUT", "/api/spots")]


# Make a six-frame video and verify that a step of two yields frames 0, 2, and 4.
def test_stream_capture_reads_mp4_frames(tmp_path: Path):
    video_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(6):
        writer.write(np.full((120, 160, 3), i * 30, dtype=np.uint8))
    writer.release()

    packets = list(StreamCapture(str(video_path), source_type="mp4", frame_step=2).iter_frames())
    assert len(packets) == 3
    assert [p.frame_index for p in packets] == [0, 2, 4]
    assert packets[0].video_time_sec is not None


def test_load_spot_zones_seeds_empty_backend_from_local_files(tmp_path: Path):
    mask = np.zeros((100, 160), dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (50, 50), 255, -1)
    cv2.imwrite(str(tmp_path / "mask.png"), mask)

    stored_spots: list[dict] = []
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/spots" and request.method == "GET":
            return httpx.Response(200, json=stored_spots)
        if request.url.path == "/auth/login":
            return httpx.Response(200, json={"access_token": "tok123", "token_type": "bearer", "username": "admin", "role": "admin"})
        if request.url.path == "/api/spots" and request.method == "PUT":
            assert request.headers.get("Authorization") == "Bearer tok123"
            body = json.loads(request.content.decode("utf-8"))
            stored_spots.clear()
            stored_spots.extend(body["spots"])
            return httpx.Response(200, json=stored_spots)
        return httpx.Response(404)

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    zones = load_spot_zones(
        "http://backend:8000",
        fallback_dir=tmp_path,
        http_client=mock_client,
        username="admin",
        password="secret",
        sync_if_empty=True,
    )
    assert [z.spot_id for z in zones] == ["P-01"]
    assert len(stored_spots) == 1
    assert calls == [("GET", "/api/spots"), ("POST", "/auth/login"), ("PUT", "/api/spots")]
