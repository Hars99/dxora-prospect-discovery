"""Merge only through identical profile URLs or explicit E3 first-party links.

Never merge by similar names, inferred demographics, or guessed handles.
"""
from app.schemas import Candidate, Prospect, SocialLink
from app.utils.urls import canonical_url

ORDER = {"A": 0, "B": 1, "C": 2, "X": 3}


def consolidate(candidates: list[Candidate], limit: int, prefer_people: bool = True) -> tuple[list[Prospect], dict[str, int]]:
    ranked = sorted(candidates, key=lambda c: (
        (c.kind != "individual") if prefer_people else False, ORDER.get(c.location_bucket, 4), -c.score,
        -len({p.platform for p in c.profiles if p.level in {"E2", "E3"}}),
        -sum(p.level == "E3" for p in c.profiles),
    ))
    groups: list[list[Candidate]] = []
    seen_by_url: dict[str, int] = {}
    for candidate in ranked:
        urls = {canonical_url(p.url) for p in candidate.profiles}
        existing = {seen_by_url[u] for u in urls if u in seen_by_url}
        if len(existing) == 1:
            group_index = next(iter(existing))
            # Cross-link merge only when one side is a first-party E3 proof OR exact anchor.
            group = groups[group_index]
            if (any(c.anchor_url == candidate.anchor_url for c in group)
                    or any(c.name.casefold() == candidate.name.casefold() and
                           {canonical_url(p.url) for p in c.profiles} & urls for c in group)
                    or any(p.level == "E3" and canonical_url(p.url) in seen_by_url for p in candidate.profiles)
                    or any(p.level == "E3" and canonical_url(p.url) in urls for c in group for p in c.profiles)):
                # Do not mix business and personal identities.
                if any(c.kind == candidate.kind for c in group):
                    group.append(candidate)
                    for u in urls:
                        if u:
                            seen_by_url[u] = group_index
                    continue
        # Two accounts with same display name do not merge.
        idx = len(groups)
        groups.append([candidate])
        for u in urls:
            if u and u not in seen_by_url:
                seen_by_url[u] = idx
    final: list[Prospect] = []
    buckets = {"A": 0, "B": 0, "C": 0}
    for group in groups:
        group.sort(key=lambda c: (ORDER.get(c.location_bucket, 4), -len(c.profiles)))
        chosen = group[0]
        links = {}
        for c in group:
            for e in c.profiles:
                if e.level not in {"E2", "E3"}:
                    continue
                links[(e.platform.value, e.url)] = SocialLink(platform=e.platform, link=e.url)
        if not links:
            continue
        final.append(Prospect(name=chosen.name, location=chosen.location, social_link=list(links.values())))
        if chosen.location_bucket in buckets:
            buckets[chosen.location_bucket] += 1
        if len(final) >= limit:
            break
    return final, buckets
