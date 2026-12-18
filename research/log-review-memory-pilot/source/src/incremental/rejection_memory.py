"""Bounded memory of actual proposal rejections, using observable inputs only.

The entry is a rejected *whole NewAllow set*.  It is never interpreted as
negative feedback for any constituent permission, subset, or superset.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import sys
from time import perf_counter


def _public_value(value):
    if isinstance(value, dict):
        return {str(k): _public_value(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((_public_value(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [_public_value(v) for v in value]
    return value


def catalogue_fingerprint(users, objects):
    """Fingerprint public catalogue contents, never a reference policy/epoch."""
    payload = _public_value(dict(users=users, objects=objects))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def permission_fingerprint(permissions):
    return hashlib.sha256(json.dumps(sorted(permissions), separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class RejectionEntry:
    new_allow: frozenset
    evidence: frozenset
    catalogue_version: str
    rejection_batch: int


class RejectionMemory:
    """Per-stream exact-set rejection memory, valid at b and b+1 only."""

    def __init__(self, trace=True):
        self.trace = trace
        self._entries = {}
        self._candidate_entries = {}
        self.catalogue_version = None
        self._counts = Counter()
        self._seconds = Counter()
        self._unique_deferrals = set()
        self._unique_deferral_key_bytes = 0
        self._entry_payload_sizes = {}
        self._entry_payload_total = 0
        self._batch = None
        self._peak_entries = 0
        self._peak_bytes = self._payload_bytes()

    def __len__(self):
        return sum(len(bucket) for bucket in self._entries.values())

    def _payload_bytes(self):
        # An estimate of retained Python payload, not process RSS.  Repeated
        # permission/string objects are deliberately counted per stored entry.
        # Cache the original estimate; measurement bookkeeping itself is not
        # added to the previously defined rejection-payload estimate.  Peak
        # updates and stats never walk the retained permissions/strings.
        return (sys.getsizeof(self._entries) + sys.getsizeof(self._candidate_entries)
                + sys.getsizeof(self._unique_deferrals) + self._unique_deferral_key_bytes
                + sum(sys.getsizeof(bucket) for bucket in self._entries.values())
                + self._entry_payload_total)

    @staticmethod
    def _entry_payload_bytes(entry):
        return (sys.getsizeof(entry) + sys.getsizeof(entry.new_allow) + sys.getsizeof(entry.evidence)
                + sum(sys.getsizeof(p) + sum(sys.getsizeof(v) for v in p) for p in entry.new_allow)
                + sum(sys.getsizeof(p) for p in entry.evidence))

    def _update_peak(self):
        self._peak_entries = max(self._peak_entries, len(self))
        self._peak_bytes = max(self._peak_bytes, self._payload_bytes())

    def stats(self):
        result = dict(self._counts)
        result.update({name: float(self._seconds[name]) for name in
                       ("catalogue_seconds", "decision_seconds", "semantic_lookup_seconds")})
        result.update(entries=len(self), peak_entries=self._peak_entries,
                      retained_payload_bytes_estimate=self._payload_bytes(),
                      peak_payload_bytes_estimate=self._peak_bytes,
                      memory_seconds=sum(self._seconds.values()))
        return result

    def note_semantic_lookup(self, seconds):
        self._counts["semantic_lookups"] += 1
        self._seconds["semantic_lookup_seconds"] += seconds

    def _remove(self, entry):
        fingerprint = permission_fingerprint(entry.new_allow)
        self._entries[fingerprint] = [e for e in self._entries.get(fingerprint, ()) if e is not entry]
        if not self._entries[fingerprint]:
            del self._entries[fingerprint]
        self._candidate_entries = {k: e for k, e in self._candidate_entries.items() if e is not entry}
        self._entry_payload_total -= self._entry_payload_sizes.pop(id(entry))

    def _event(self, decision, reason, batch, candidate_id=None, review_ordinal=0,
               policy_revision=0, new_allow=frozenset(), evidence=frozenset(), entry=None):
        if not self.trace:
            return None
        return dict(batch=batch, policy_revision=policy_revision, review_ordinal=review_ordinal,
                    candidate_id=candidate_id, decision=decision, reason=reason,
                    new_allow=sorted(new_allow), new_allow_sha256=permission_fingerprint(new_allow),
                    new_allow_count=len(new_allow), evidence=sorted(evidence),
                    rejection_batch=entry.rejection_batch if entry is not None else None,
                    expires_after_batch=entry.rejection_batch + 1 if entry is not None else None,
                    catalogue_version=self.catalogue_version, memory_entries=len(self))

    def prepare(self, batch, users, objects):
        """Invalidate on observable catalogue change and prune expired entries."""
        started = perf_counter()
        if batch != self._batch:
            self._unique_deferrals.clear()
            self._unique_deferral_key_bytes = 0
            self._batch = batch
        version = catalogue_fingerprint(users, objects)
        events = []
        if self.catalogue_version is not None and version != self.catalogue_version:
            previous_entries = len(self)
            self._entries.clear()
            self._candidate_entries.clear()
            self._entry_payload_sizes.clear()
            self._entry_payload_total = 0
            self._counts["catalogue_resets"] += 1
            self.catalogue_version = version
            event = self._event("reset", "catalog_changed", batch)
            if event is not None:
                event["discarded_entries"] = previous_entries
                events.append(event)
        self.catalogue_version = version
        expired = [e for bucket in self._entries.values() for e in bucket
                   if batch > e.rejection_batch + 1]
        for entry in sorted(expired, key=lambda e: (e.rejection_batch, permission_fingerprint(e.new_allow))):
            self._remove(entry)
            self._counts["expired_entries"] += 1
            event = self._event("expire", "horizon_expired", batch,
                                new_allow=entry.new_allow, evidence=entry.evidence, entry=entry)
            if event is not None:
                events.append(event)
        self._seconds["catalogue_seconds"] += perf_counter() - started
        return events

    def inspect(self, new_allow, requested, batch, candidate_id, review_ordinal, policy_revision):
        """Return (defer,event); this operation never records feedback."""
        started = perf_counter()
        new_allow = frozenset(new_allow)
        evidence = frozenset(new_allow & requested)
        fingerprint = permission_fingerprint(new_allow)
        self._counts["checks"] += 1
        bucket = self._entries.get(fingerprint, ())
        self._counts["hash_bucket_candidates"] += len(bucket)
        entry = next((e for e in bucket if e.new_allow == new_allow), None)
        reason = "fresh"
        deferred = False
        if entry is not None:
            self._counts["exact_set_matches"] += 1
            if evidence - entry.evidence:
                self._remove(entry)
                self._counts["new_demand_reopens"] += 1
                reason = "new_demand"
            else:
                deferred = True
                reason = "exact_rejection_in_horizon"
                self._counts["deferral_checks"] += 1
                key = (batch, candidate_id, entry.new_allow)
                if key not in self._unique_deferrals:
                    self._unique_deferrals.add(key)
                    self._unique_deferral_key_bytes += sys.getsizeof(key)
                    self._counts["distinct_deferrals"] += 1
                    self._update_peak()
        else:
            prior = self._candidate_entries.get(candidate_id)
            if prior is not None and prior.new_allow != new_allow:
                reason = "new_allow_changed"
                self._counts["changed_new_allow_reopens"] += 1
        event = self._event("deferred" if deferred else "eligible", reason, batch,
                            candidate_id, review_ordinal, policy_revision, new_allow, evidence, entry)
        self._seconds["decision_seconds"] += perf_counter() - started
        return deferred, event

    def record_rejection(self, new_allow, requested, batch, candidate_id, review_ordinal, policy_revision):
        """Record only an actual rejection of a nonempty proposal."""
        if not new_allow:
            return None
        started = perf_counter()
        new_allow = frozenset(new_allow)
        evidence = frozenset(new_allow & requested)
        fingerprint = permission_fingerprint(new_allow)
        prior = next((e for e in self._entries.get(fingerprint, ()) if e.new_allow == new_allow), None)
        if prior is not None:
            self._remove(prior)
        entry = RejectionEntry(new_allow, evidence, self.catalogue_version, batch)
        self._entries.setdefault(fingerprint, []).append(entry)
        self._candidate_entries[candidate_id] = entry
        payload_bytes = self._entry_payload_bytes(entry)
        self._entry_payload_sizes[id(entry)] = payload_bytes
        self._entry_payload_total += payload_bytes
        self._counts["recorded_rejections"] += 1
        self._update_peak()
        event = self._event("record_rejection", "feedback_rejected", batch, candidate_id,
                            review_ordinal, policy_revision, new_allow, evidence, entry)
        self._seconds["decision_seconds"] += perf_counter() - started
        return event
