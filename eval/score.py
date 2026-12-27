"""python eval/score.py ANSWERS_FILE REPLY.json [REPLY.json ...]   Prints the score overall and by topic."""
import json
import sys
from collections import defaultdict


def right(t, given) -> bool:
    want, how = t["answer"], t["how"]
    try:
        if how == "count":
            return int(float(given)) == want
        if how == "time":
            return abs(float(str(given).rstrip("s ")) - want) <= 0.15
    except (TypeError, ValueError):
        return False
    if how == "list":
        given = given if isinstance(given, list) else str(given).split(",")
        return [str(g).strip().lower() for g in given] == want
    return str(given).strip().lower() == want


truth, given = json.load(open(sys.argv[1])), {}
for f in sys.argv[2:]:
    given |= json.load(open(f))
topics = defaultdict(list)
for k, t in truth.items():
    ok = right(t, given.get(k))
    topics[t["topic"]].append(ok)
    if not ok:
        print(f"  miss {k} ({t['topic']}): wanted {t['answer']}, got {given.get(k)}")
total = [x for v in topics.values() for x in v]
print(f"{sum(total)}/{len(total)} = {sum(total) / len(total):.0%}   " + "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in topics.items()))
