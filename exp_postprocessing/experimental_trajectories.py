"""Extract and heuristically classify cell trajectories from Nikon ND2 files.

The cell-type assignment is intentionally based on mobility, not fluorescence
channel names: tracks in the most mobile fraction are labelled ``NK`` and the
remaining tracks ``target``.  This is a working hypothesis until the staining
protocol is known.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Detection:
    frame: int
    x_px: float
    y_px: float
    area_px: int
    intensity: float


@dataclass
class Track:
    channel: int
    track_id: int
    detections: list[Detection]

    @property
    def cell_id(self) -> str:
        """Unique name. ``track_id`` restarts in every channel, so it is not unique by itself."""
        return f"ch{self.channel}_cell{self.track_id}"

    @property
    def mobility_px_per_frame(self) -> float:
        if len(self.detections) < 2:
            return 0.0
        points = np.array([(d.x_px, d.y_px) for d in self.detections])
        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        frame_deltas = np.diff([d.frame for d in self.detections])
        return float(np.mean(distances / np.maximum(frame_deltas, 1)))


def detect_objects(
    image: np.ndarray,
    *,
    frame: int,
    min_area: int = 8,
    max_area: int = 2_000,
    sigma: float = 1.2,
    threshold_sigma: float = 4.0,
) -> list[Detection]:
    """Detect fluorescent objects using a robust, frame-local threshold."""
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got shape {image.shape}")

    smoothed = ndimage.gaussian_filter(image.astype(np.float32), sigma=sigma)
    median = float(np.median(smoothed))
    mad = float(np.median(np.abs(smoothed - median)))
    threshold = median + threshold_sigma * max(1.4826 * mad, 1.0)
    mask = smoothed > threshold
    labels, count = ndimage.label(mask)
    detections: list[Detection] = []

    for label_id in range(1, count + 1):
        component = labels == label_id
        area = int(component.sum())
        if not min_area <= area <= max_area:
            continue
        y_px, x_px = ndimage.center_of_mass(smoothed, labels, label_id)
        detections.append(
            Detection(
                frame=frame,
                x_px=float(x_px),
                y_px=float(y_px),
                area_px=area,
                intensity=float(smoothed[component].mean()),
            )
        )
    return detections


def link_detections(
    detections_by_frame: Iterable[list[Detection]],
    *,
    channel: int,
    max_distance_px: float = 40.0,
    max_gap: int = 1,
    min_track_length: int = 5,
) -> list[Track]:
    """Link detections with greedy one-to-one nearest-neighbour matching."""
    active: list[Track] = []
    completed: list[Track] = []
    next_id = 0

    for frame, detections in enumerate(detections_by_frame):
        candidates: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(active):
            last = track.detections[-1]
            if frame - last.frame > max_gap:
                continue
            for detection_index, detection in enumerate(detections):
                distance = float(
                    np.hypot(detection.x_px - last.x_px, detection.y_px - last.y_px)
                )
                if distance <= max_distance_px:
                    candidates.append((distance, track_index, detection_index))

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, track_index, detection_index in sorted(candidates):
            if track_index in matched_tracks or detection_index in matched_detections:
                continue
            active[track_index].detections.append(detections[detection_index])
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

        still_active: list[Track] = []
        for track_index, track in enumerate(active):
            if track_index not in matched_tracks and frame - track.detections[-1].frame > max_gap:
                if len(track.detections) >= min_track_length:
                    completed.append(track)
            else:
                still_active.append(track)
        active = still_active

        for detection_index, detection in enumerate(detections):
            if detection_index not in matched_detections:
                active.append(
                    Track(channel=channel, track_id=next_id, detections=[detection])
                )
                next_id += 1

    completed.extend(
        track for track in active if len(track.detections) >= min_track_length
    )
    return completed


def classify_tracks(tracks: list[Track], nk_fraction: float = 0.5) -> dict[str, str]:
    """Label the most mobile tracks as NK and the rest as target, keyed by ``cell_id``."""
    if not 0.0 < nk_fraction < 1.0:
        raise ValueError("nk_fraction must be strictly between 0 and 1")
    if not tracks:
        return {}
    if len({track.cell_id for track in tracks}) != len(tracks):
        raise ValueError("tracks must have unique channel and track_id combinations")
    order = np.argsort([-track.mobility_px_per_frame for track in tracks], kind="stable")
    nk_count = max(1, int(np.ceil(len(tracks) * nk_fraction)))
    labels = {track.cell_id: "target" for track in tracks}
    for index in order[:nk_count]:
        labels[tracks[int(index)].cell_id] = "NK"
    return labels


def _channel_names(nd2_file: object) -> list[str]:
    metadata = nd2_file.metadata
    return [str(channel.channel.name) for channel in metadata.channels]


def _fluorescence_channels(nd2_file: object) -> list[int]:
    channels = nd2_file.metadata.channels
    return [
        index
        for index, channel in enumerate(channels)
        if "fluorescence" in {flag.lower() for flag in channel.microscope.modalityFlags}
    ]


def _frame_times_seconds(nd2_file: object, frame_count: int) -> np.ndarray:
    events = nd2_file.events()
    if len(events) == frame_count and all("Time [s]" in event for event in events):
        return np.array([float(event["Time [s]"]) for event in events])
    period_ms = nd2_file.experiment[0].parameters.periodMs
    return np.arange(frame_count, dtype=float) * float(period_ms) / 1_000.0


def extract_file(
    input_path: Path,
    output_path: Path,
    *,
    nk_fraction: float = 0.5,
    min_area: int = 8,
    max_area: int = 2_000,
    max_distance_px: float = 40.0,
    min_track_length: int = 5,
) -> int:
    """Extract all fluorescent-channel tracks from one ND2 file into a CSV."""
    try:
        from nd2 import ND2File
    except ImportError as error:
        raise RuntimeError("Install the ND2 reader with `pip install nd2`") from error

    with ND2File(input_path) as nd2_file:
        array = nd2_file.asarray()
        if array.ndim != 4 or array.shape[1] < 2:
            raise ValueError(f"Expected a T,C,Y,X ND2 stack, got shape {array.shape}")
        pixel_size_um = float(nd2_file.voxel_size().x)
        times = _frame_times_seconds(nd2_file, array.shape[0])
        names = _channel_names(nd2_file)
        fluorescence_channels = _fluorescence_channels(nd2_file)
        wavelengths = [
            getattr(channel.channel, "emissionLambdaNm", None)
            for channel in nd2_file.metadata.channels
        ]

        tracks: list[Track] = []
        for channel in fluorescence_channels:
            detections = [
                detect_objects(
                    array[frame, channel],
                    frame=frame,
                    min_area=min_area,
                    max_area=max_area,
                )
                for frame in range(array.shape[0])
            ]
            tracks.extend(
                link_detections(
                    detections,
                    channel=channel,
                    max_distance_px=max_distance_px,
                    min_track_length=min_track_length,
                )
            )

    labels = classify_tracks(tracks, nk_fraction=nk_fraction)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with output_path.open("w", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "file",
                "cell_id",
                "cell_type",
                "channel",
                "channel_name",
                "emission_wavelength_nm",
                "frame",
                "time_s",
                "x",
                "y",
                "x_px",
                "y_px",
                "area_px",
                "mean_intensity",
                "mobility_um_per_min",
            ],
        )
        writer.writeheader()
        frame_interval_s = float(np.median(np.diff(times))) if len(times) > 1 else np.inf
        for track in tracks:
            mobility_um_per_min = (
                track.mobility_px_per_frame * pixel_size_um * 60.0 / frame_interval_s
            )
            for detection in track.detections:
                writer.writerow(
                    {
                        "file": input_path.name,
                        "cell_id": track.cell_id,
                        "cell_type": labels[track.cell_id],
                        "channel": track.channel,
                        "channel_name": names[track.channel],
                        "emission_wavelength_nm": wavelengths[track.channel],
                        "frame": detection.frame,
                        "time_s": times[detection.frame],
                        "x": detection.x_px * pixel_size_um,
                        "y": detection.y_px * pixel_size_um,
                        "x_px": detection.x_px,
                        "y_px": detection.y_px,
                        "area_px": detection.area_px,
                        "mean_intensity": detection.intensity,
                        "mobility_um_per_min": mobility_um_per_min,
                    }
                )
                rows += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="ND2 files or directories")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("experimental_data/cleaned"))
    parser.add_argument(
        "--nk-fraction",
        type=float,
        default=0.5,
        help="Fraction of the most mobile tracks labelled NK (default: 0.5)",
    )
    parser.add_argument("--min-area", type=int, default=8)
    parser.add_argument("--max-area", type=int, default=2_000)
    parser.add_argument("--max-distance-px", type=float, default=40.0)
    parser.add_argument("--min-track-length", type=int, default=5)
    args = parser.parse_args()

    inputs = [
        path
        for item in args.input
        for path in (sorted(item.glob("*.nd2")) if item.is_dir() else [item])
    ]
    if not inputs:
        parser.error("No ND2 files found")
    for input_path in inputs:
        output_path = args.output_dir / f"{input_path.stem}.csv"
        rows = extract_file(
            input_path,
            output_path,
            nk_fraction=args.nk_fraction,
            min_area=args.min_area,
            max_area=args.max_area,
            max_distance_px=args.max_distance_px,
            min_track_length=args.min_track_length,
        )
        print(f"{input_path} -> {output_path} ({rows} detections)")


if __name__ == "__main__":
    main()
