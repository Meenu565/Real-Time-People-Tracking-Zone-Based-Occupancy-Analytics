from collections import defaultdict


class ZoneAnalytics:
    def __init__(self, zones, fps):
        self.zones = zones
        self.fps = fps
        self.zone_ids = [z["id"] for z in zones]

        self.current_zone_by_track = {}
        self.current_occupancy = defaultdict(set)
        self.unique_visitors = defaultdict(set)
        self.enter_frame_by_track_zone = {}
        self.dwell_times = defaultdict(list)
        self.transition_counts = defaultdict(int)
        self.events = []
        self.frame_log = []
        
        # New metrics for advanced analytics
        self.track_first_frame = {}
        self.track_last_frame = {}
        self.entry_counts = defaultdict(int)
        self.exit_counts = defaultdict(int)
        self.total_unique_tracks = set()

        self.peak_occupancy = {
            z["id"]: {"count": 0, "frame": 0, "timestamp_sec": 0.0}
            for z in zones
        }

    def _timestamp(self, frame_number):
        return round(frame_number / self.fps, 2) if self.fps > 0 else 0.0

    def _log_event(self, frame_number, event_type, track_id, zone_from, zone_to):
        self.events.append({
            "frame": frame_number,
            "timestamp_sec": self._timestamp(frame_number),
            "type": event_type,
            "track_id": track_id,
            "zone_from": zone_from,
            "zone_to": zone_to
        })

    def _close_dwell(self, track_id, zone_id, exit_frame):
        key = (track_id, zone_id)
        if key in self.enter_frame_by_track_zone:
            enter_frame = self.enter_frame_by_track_zone.pop(key)
            duration = (exit_frame - enter_frame) / self.fps if self.fps > 0 else 0
            if duration > 0:
                self.dwell_times[zone_id].append(round(duration, 2))

    def update(self, frame_number, active_tracks):
        """Process one frame worth of confirmed tracks."""
        active_ids = {t["track_id"] for t in active_tracks}
        previous_ids = set(self.current_zone_by_track.keys())

        # Handle lost tracks
        lost_ids = previous_ids - active_ids
        for track_id in lost_ids:
            prev_zone = self.current_zone_by_track.pop(track_id)
            if prev_zone >= 0:
                self.current_occupancy[prev_zone].discard(track_id)
                self._close_dwell(track_id, prev_zone, frame_number)
                self._log_event(frame_number, "exit", track_id, prev_zone, None)
                self.exit_counts[prev_zone] += 1

        # Handle active tracks
        for item in active_tracks:
            track_id = item["track_id"]
            zone_id = item["zone_id"]
            prev_zone = self.current_zone_by_track.get(track_id)
            
            self.total_unique_tracks.add(track_id)
            if track_id not in self.track_first_frame:
                self.track_first_frame[track_id] = frame_number
            self.track_last_frame[track_id] = frame_number

            if prev_zone is None:
                # New track
                self.current_zone_by_track[track_id] = zone_id
                if zone_id >= 0:
                    self.current_occupancy[zone_id].add(track_id)
                    self.entry_counts[zone_id] += 1
                    first_time_here = track_id not in self.unique_visitors[zone_id]
                    self.unique_visitors[zone_id].add(track_id)
                    self.enter_frame_by_track_zone[(track_id, zone_id)] = frame_number
                    self._log_event(
                        frame_number,
                        "enter" if first_time_here else "re-entry",
                        track_id,
                        None,
                        zone_id
                    )

            elif prev_zone != zone_id:
                # Zone changed
                if prev_zone >= 0:
                    self.current_occupancy[prev_zone].discard(track_id)
                    self.exit_counts[prev_zone] += 1
                    self._close_dwell(track_id, prev_zone, frame_number)
                    self._log_event(frame_number, "exit", track_id, prev_zone, None)

                self.current_zone_by_track[track_id] = zone_id

                if zone_id >= 0:
                    self.current_occupancy[zone_id].add(track_id)
                    self.entry_counts[zone_id] += 1
                    first_time_here = track_id not in self.unique_visitors[zone_id]
                    self.unique_visitors[zone_id].add(track_id)
                    self.enter_frame_by_track_zone[(track_id, zone_id)] = frame_number

                    if prev_zone is not None and prev_zone >= 0:
                        self.transition_counts[(prev_zone, zone_id)] += 1
                        self._log_event(frame_number, "transition", track_id, prev_zone, zone_id)
                    else:
                        self._log_event(
                            frame_number,
                            "enter" if first_time_here else "re-entry",
                            track_id,
                            None,
                            zone_id
                        )

        # Update peak occupancy
        for zone in self.zones:
            zid = zone["id"]
            count = len(self.current_occupancy[zid])
            if count > self.peak_occupancy[zid]["count"]:
                self.peak_occupancy[zid] = {
                    "count": count,
                    "frame": frame_number,
                    "timestamp_sec": self._timestamp(frame_number)
                }

        # Log frame-level occupancy
        row = {
            "frame": frame_number,
            "timestamp_sec": self._timestamp(frame_number),
            "total_tracked_people": len(active_tracks)
        }
        for zone in self.zones:
            row[f"zone_{zone['id']}_occupancy"] = len(self.current_occupancy[zone["id"]])
        self.frame_log.append(row)

    def get_live_occupancy(self):
        return {z["id"]: len(self.current_occupancy[z["id"]]) for z in self.zones}

    def build_summary(self):
        summary = {}
        total_visitors = set()
        for zid in self.unique_visitors:
            total_visitors.update(self.unique_visitors[zid])
            
        track_lifetimes = []
        for tid in self.total_unique_tracks:
            life = (self.track_last_frame[tid] - self.track_first_frame[tid]) / self.fps if self.fps > 0 else 0
            track_lifetimes.append(round(life, 2))

        for zone in self.zones:
            zid = zone["id"]
            dwell_list = self.dwell_times[zid]
            avg_dwell = round(sum(dwell_list) / len(dwell_list), 2) if dwell_list else 0.0

            summary[zone["name"]] = {
                "zone_id": zid,
                "unique_visitors": len(self.unique_visitors[zid]),
                "average_dwell_time_sec": avg_dwell,
                "peak_occupancy": self.peak_occupancy[zid]["count"],
                "peak_timestamp_sec": self.peak_occupancy[zid]["timestamp_sec"],
                "peak_frame": self.peak_occupancy[zid]["frame"],
                "dwell_samples": len(dwell_list),
                "entries": self.entry_counts[zid],
                "exits": self.exit_counts[zid]
            }
            
        summary["_meta"] = {
            "total_people_tracked": len(self.total_unique_tracks),
            "total_unique_visitors": len(total_visitors),
            "total_zones": len(self.zones),
            "track_lifetimes": track_lifetimes,
            "fps": self.fps
        }
        return summary

    def build_transition_matrix(self):
        names = [z["name"] for z in self.zones]
        id_to_index = {z["id"]: i for i, z in enumerate(self.zones)}
        n = len(self.zones)
        matrix = [[0 for _ in range(n)] for _ in range(n)]

        for (from_id, to_id), count in self.transition_counts.items():
            r = id_to_index[from_id]
            c = id_to_index[to_id]
            matrix[r][c] = count

        return matrix, names
