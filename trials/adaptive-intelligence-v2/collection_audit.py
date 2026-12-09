"""Read-only acquisition report inventory; never weakens acquisition checks."""
from collections import Counter,defaultdict

VERIFIED={"downloaded","already_saved","captured"}

def summarize(report):
    publishers=defaultdict(Counter);failed=Counter();statuses=Counter()
    for row in report["editions"]:
        status=row.get("status","unknown")
        statuses[status]+=1
        pub=row.get("publisher") or "unknown"
        publishers[pub][status]+=1
        if status not in VERIFIED or not row.get("file"):failed[status]+=1
    verified=sum(row.get("status") in VERIFIED and bool(row.get("file")) for row in report["editions"])
    return {"schema":"adaptive-acquisition-report-audit-v1","issue_date":report.get("issue_date_ist"),
            "records":len(report["editions"]),"verified_status_with_file_reference":verified,
            "not_eligible_records":len(report["editions"])-verified,
            "by_status":dict(statuses),"not_eligible_by_status":dict(failed),
            "publishers":{p:dict(s) for p,s in publishers.items()},
            "note":"Report-level status only; input existence, hashes and page counts are checked during baseline mapping. Not publisher catalog completeness or measured accuracy."}
