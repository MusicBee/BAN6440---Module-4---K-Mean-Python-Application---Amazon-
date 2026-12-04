"""Discover and load route-level JSON data from the AWS challenge files."""
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


def _read_json(path: Path) -> Any:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _walk_json_files(root: Path) -> Iterable[Path]:
    """Yield JSON and compressed JSON files recursively."""
    yield from root.rglob("*.json")
    yield from root.rglob("*.json.gz")


def _extract_route_objects(payload: Any) -> List[Dict[str, Any]]:
    """Normalize common route JSON layouts into a list of route dictionaries."""
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []
    # Route files often contain a route object directly. Collection wrappers
    # are also handled without assuming a single fixed top-level key.
    for key in ("routes", "data", "route_data"):
        value = payload.get(key)
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
    if any(k in payload for k in ("route_id", "routeId", "stops", "route_score")):
        return [payload]
    return [v for v in payload.values() if isinstance(v, dict) and
            any(k in v for k in ("route_id", "routeId", "stops", "route_score"))]


def load_route_records(data_dir: Path, max_routes: Optional[int] = None) -> List[Dict[str, Any]]:
    """Read route JSON records. Raises a clear error when no JSON files are found."""
    paths = sorted(_walk_json_files(Path(data_dir)))
    if not paths:
        raise FileNotFoundError(
            f"No .json or .json.gz files found under {data_dir}. "
            "Download the AWS dataset first using download_data.py."
        )
    records: List[Dict[str, Any]] = []
    for path in paths:
        try:
            records.extend(_extract_route_objects(_read_json(path)))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            print(f"Skipping unreadable file {path}: {exc}")
        if max_routes is not None and len(records) >= max_routes:
            return records[:max_routes]
    if not records:
        raise ValueError(
            "JSON files were found but no route objects could be extracted. "
            "Inspect the dataset's documented JSON structure and adapt "
            "_extract_route_objects() if necessary."
        )
    return records


def _first(mapping: Dict[str, Any], *keys: str, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def routes_to_frame(routes: List[Dict[str, Any]]) -> pd.DataFrame:
    """Create interpretable numeric route features from route/stop/package fields.

    This feature builder is deliberately defensive: unavailable features are
    left missing and imputed later rather than fabricated.
    """
    rows = []
    for index, route in enumerate(routes):
        stops = _first(route, "stops", "Stops", default=[])
        if not isinstance(stops, (list, dict)):
            stops = []
        stop_list = list(stops.values()) if isinstance(stops, dict) else stops
        dropoffs = []
        package_count = 0
        service_seconds = []
        latitudes, longitudes = [], []
        zone_ids = set()
        stop_types = []

        for stop in stop_list:
            if not isinstance(stop, dict):
                continue
            stop_type = str(_first(stop, "type", "stop_type", "Type", default="")).lower()
            stop_types.append(stop_type)
            if "dropoff" in stop_type or "delivery" in stop_type:
                dropoffs.append(stop)
            packages = _first(stop, "packages", "Packages", default=[])
            if isinstance(packages, (list, dict)):
                package_count += len(packages)
                package_items = list(packages.values()) if isinstance(packages, dict) else packages
                for package in package_items:
                    if isinstance(package, dict):
                        svc = _first(package, "planned_service_time", "service_time", "plannedServiceTime")
                        if svc is not None:
                            try: service_seconds.append(float(svc))
                            except (TypeError, ValueError): pass
            lat = _first(stop, "lat", "latitude", "Latitude")
            lon = _first(stop, "lng", "lon", "longitude", "Longitude")
            try:
                if lat is not None: latitudes.append(float(lat))
                if lon is not None: longitudes.append(float(lon))
            except (TypeError, ValueError):
                pass
            zone = _first(stop, "zone_id", "zoneId", "Zone ID")
            if zone is not None: zone_ids.add(str(zone))

        # Some versions store packages as a dictionary keyed by package ID.
        if package_count == 0:
            package_count = sum(
                len(s.get("packages", [])) for s in stop_list if isinstance(s, dict)
                and isinstance(s.get("packages", []), (list, dict))
            )

        route_id = _first(route, "route_id", "routeId", "Route ID", default=f"route_{index}")
        station = _first(route, "station_code", "stationCode", "Station code")
        capacity = _first(route, "executor_capacity", "executorCapacity", "Executor capacity")
        score = _first(route, "route_score", "routeScore", "Route score")
        observed = _first(route, "actual", "observed_sequence", "observedSequence", default=[])
        observed_count = len(observed) if isinstance(observed, (list, dict, str)) else 0

        rows.append({
            "route_id": str(route_id),
            "station_code": str(station) if station is not None else "unknown",
            "route_score": str(score).lower() if score is not None else "unknown",
            "executor_capacity_cm3": _to_float(capacity),
            "stop_count": len(stop_list),
            "dropoff_count": len(dropoffs),
            "package_count": package_count,
            "packages_per_dropoff": package_count / len(dropoffs) if dropoffs else None,
            "mean_service_seconds": sum(service_seconds) / len(service_seconds) if service_seconds else None,
            "total_service_seconds": sum(service_seconds) if service_seconds else None,
            "latitude_span": max(latitudes) - min(latitudes) if len(latitudes) >= 2 else None,
            "longitude_span": max(longitudes) - min(longitudes) if len(longitudes) >= 2 else None,
            "unique_zone_count": len(zone_ids),
            "observed_sequence_count": observed_count,
        })
    return pd.DataFrame(rows)


def _to_float(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
