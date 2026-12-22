"""Dataset loading + data-quality checks.

Real benchmark: BEIR SciFact (5,183 abstracts, 300 test queries with relevance
judgements), downloaded automatically from the BEIR project site — no account,
no manual download. A small built-in sample corpus keeps the demo runnable
offline; it is a smoke test, never a reported result.
"""
import csv
import hashlib
import json
import statistics
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download_beir(name: str = "scifact") -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / name
    if (target / "corpus.jsonl").exists():
        return target
    zip_path = DATA_DIR / f"{name}.zip"
    print(f"Downloading BEIR {name} from {BEIR_URL.format(name=name)} ...")
    urllib.request.urlretrieve(BEIR_URL.format(name=name), zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(DATA_DIR)
    return target


def load_beir(name: str = "scifact", split: str = "test"):
    """Returns (doc_ids, doc_texts, titles, queries, qrels).
    queries: {qid: text}; qrels: {qid: {doc_id: grade}} for the given split."""
    root = download_beir(name)
    doc_ids, doc_texts, titles = [], [], {}
    with open(root / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            doc_id = str(row["_id"])
            title = (row.get("title") or "").strip()
            doc_ids.append(doc_id)
            titles[doc_id] = title
            doc_texts.append(f"{title}. {row.get('text', '')}".strip())
    queries = {}
    with open(root / "queries.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / f"{split}.tsv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            qid, doc_id, grade = row["query-id"], row["corpus-id"], int(row["score"])
            if grade > 0:
                qrels.setdefault(str(qid), {})[str(doc_id)] = grade
    queries = {qid: queries[qid] for qid in qrels if qid in queries}
    return doc_ids, doc_texts, titles, queries, qrels


# --- Built-in sample: product-support style docs for an offline demo --------
SAMPLE_DOCS = [
    ("d01", "Reset your Microsoft account password", "If you forgot your password, use the account recovery page to reset it with a verification code sent to your email or phone."),
    ("d02", "Fix Teams microphone not working", "Check microphone permissions in Windows privacy settings, select the correct input device in Teams device settings, and restart the app."),
    ("d03", "Outlook emails stuck in Outbox", "Large attachments, offline mode, or a corrupted OST file can stop Outlook sending mail. Switch to online mode and check the Outbox folder."),
    ("d04", "Share an Excel workbook for co-authoring", "Upload the workbook to OneDrive or SharePoint, then use Share to invite people so multiple users can edit the same spreadsheet at once."),
    ("d05", "Deploy a web app to Azure App Service", "Create an App Service plan, publish your code with GitHub Actions or the Azure CLI, and configure environment variables in application settings."),
    ("d06", "Copilot in Word: draft and summarise", "Copilot can draft documents from a prompt, summarise long files, and rewrite paragraphs in a different tone inside Microsoft Word."),
    ("d07", "Windows update error 0x80070002", "This error means update files are missing. Run the Windows Update troubleshooter and clear the SoftwareDistribution download cache."),
    ("d08", "Two-step verification and authenticator app", "Add the Microsoft Authenticator app as a second factor so sign-in requires a code or approval in addition to your password."),
    ("d09", "Recover deleted files in OneDrive", "Deleted OneDrive files stay in the recycle bin for 30 days and can be restored; version history recovers earlier copies of a file."),
    ("d10", "Power BI: connect to a SQL database", "Use Get Data to connect Power BI Desktop to SQL Server, choose import or DirectQuery mode, and build relationships between tables."),
    ("d11", "VS Code debugger breakpoints not hit", "Check launch.json configuration, source maps for transpiled code, and that the program runs the file where the breakpoint is set."),
    ("d12", "Surface pen not writing", "Replace the pen battery, re-pair Bluetooth, and check pen drivers in Device Manager if the Surface Pen stops inking."),
    ("d13", "SharePoint permissions and site access", "Site owners grant access through permission groups; sharing links can allow viewing or editing without adding users to the site."),
    ("d14", "Azure cost management and budgets", "Set budgets and alerts in Azure Cost Management to track subscription spend and get notified before costs exceed a threshold."),
    ("d15", "Teams meeting recording and transcription", "Record a Teams meeting to save video to OneDrive; live transcription produces a searchable text transcript of speakers."),
    ("d16", "Excel pivot table from raw data", "Select the data range, insert a PivotTable, and drag fields into rows, columns and values to summarise totals by category."),
    ("d17", "Git branching strategy for teams", "Use short-lived feature branches, pull requests with code review, and a protected main branch to keep releases stable."),
    ("d18", "SQL query slow: missing index", "A full table scan on a large table usually means a missing index on the filtered column; check the execution plan."),
    ("d19", "Python virtual environment setup", "Create an isolated environment with python -m venv, activate it, and install packages with pip so projects do not conflict."),
    ("d20", "Accessibility: screen reader in Windows", "Narrator is the built-in Windows screen reader; start it with Ctrl plus Windows plus Enter and navigate with scan mode."),
]

SAMPLE_QUERIES = {
    "q1": "I forgot my password and cannot sign in",
    "q2": "my microphone does not work in a Teams call",
    "q3": "how do I get back a file I deleted from OneDrive",
    "q4": "summarise a long document with AI in Word",
    "q5": "database query is slow and scans the whole table",
    "q6": "record and transcribe an online meeting",
    "q7": "set a budget alert for cloud spending",
    "q8": "edit the same spreadsheet together with my team",
}
SAMPLE_QRELS = {
    "q1": {"d01": 2, "d08": 1},
    "q2": {"d02": 2},
    "q3": {"d09": 2},
    "q4": {"d06": 2},
    "q5": {"d18": 2, "d10": 1},
    "q6": {"d15": 2},
    "q7": {"d14": 2},
    "q8": {"d04": 2, "d13": 1},
}


def load_sample():
    doc_ids = [d[0] for d in SAMPLE_DOCS]
    titles = {d[0]: d[1] for d in SAMPLE_DOCS}
    texts = [f"{d[1]}. {d[2]}" for d in SAMPLE_DOCS]
    return doc_ids, texts, titles, dict(SAMPLE_QUERIES), {k: dict(v) for k, v in SAMPLE_QRELS.items()}


def quality_report(doc_ids, doc_texts, queries, qrels) -> dict:
    """The checks an Applied Scientist runs before trusting any metric."""
    lengths = [len(t.split()) for t in doc_texts]
    hashes = Counter(hashlib.md5(t.lower().encode()).hexdigest() for t in doc_texts)
    doc_set = set(doc_ids)
    return {
        "documents": len(doc_ids),
        "queries_with_qrels": len(qrels),
        "empty_documents": sum(1 for t in doc_texts if not t.strip()),
        "exact_duplicate_documents": sum(c - 1 for c in hashes.values() if c > 1),
        "doc_words_median": statistics.median(lengths) if lengths else 0,
        "doc_words_p95": sorted(lengths)[int(0.95 * len(lengths))] if lengths else 0,
        "relevant_docs_per_query_mean": (
            sum(len(v) for v in qrels.values()) / len(qrels) if qrels else 0
        ),
        "qrels_pointing_to_missing_docs": sum(
            1 for grades in qrels.values() for d in grades if d not in doc_set
        ),
        "queries_missing_text": sum(1 for qid in qrels if qid not in queries),
    }
