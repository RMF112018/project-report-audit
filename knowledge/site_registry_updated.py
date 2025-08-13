#!/usr/bin/env python3
"""
Site Registry Runbook (hardened for Graph/SPO permissions)
- Uses Managed Identity (or Azure workload identity) via azure-identity
- Enumerates sites via Graph (Sites.Read.All). If 403, falls back to SharePoint Search REST on admin site (requires app access).
- Creates/updates the "Site Registry" list via SharePoint REST (avoids needing Graph write).
- Optionally fetches SharePoint usage (Reports.Read.All). If missing, continues without LastActivity.

Environment variables expected (set in Automation account / runbook variables):
  TENANT_NAME                e.g., 'kmeholding'                 (used to compose SPO resource)
  REGISTRY_SITE_URL          e.g., 'https://kmeholding.sharepoint.com/sites/Index'
  REGISTRY_LIST_TITLE        e.g., 'Site Registry'
  ADMIN_SITE_URL             e.g., 'https://kmeholding-admin.sharepoint.com'
  INCLUDE_PERSONAL           'true' | 'false'  (default false)
  TIMEOUT_SECONDS            request timeout (default 60)
"""

import os
import sys
import time
import json
import logging
from datetime import datetime
from urllib.parse import urlparse, quote

import requests

# Azure identity (managed identity or workload identity)
try:
    from azure.identity import DefaultAzureCredential, ManagedIdentityCredential
except Exception as ex:
    print("FATAL: azure-identity module not available. Please add it to the Automation account.")
    raise

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("site-registry")

# -----------------------------
# Config
# -----------------------------
TENANT_NAME       = os.getenv("TENANT_NAME", "").strip()
REGISTRY_SITE_URL = os.getenv("REGISTRY_SITE_URL", "").strip()
REGISTRY_LIST     = os.getenv("REGISTRY_LIST_TITLE", "Site Registry").strip()
ADMIN_SITE_URL    = os.getenv("ADMIN_SITE_URL", "").strip()
INCLUDE_PERSONAL  = os.getenv("INCLUDE_PERSONAL", "false").strip().lower() == "true"
TIMEOUT           = int(os.getenv("TIMEOUT_SECONDS", "60"))

if not TENANT_NAME or not REGISTRY_SITE_URL:
    log.error("TENANT_NAME and REGISTRY_SITE_URL must be provided via environment variables.")
    sys.exit(1)

GRAPH_SCOPE = "https://graph.microsoft.com/.default"
# SPO resource is the hostname root (multi-resource tokens). For MSAL v2 / azure-identity you can request .default
SPO_SCOPE   = f"https://{TENANT_NAME}.sharepoint.com/.default"

# -----------------------------
# HTTP helpers
# -----------------------------
def _new_session():
    s = requests.Session()
    s.headers["Accept"] = "application/json;odata=nometadata"
    s.headers["Content-Type"] = "application/json;odata=nometadata"
    s.timeout = TIMEOUT
    return s

def _ensure_ok(resp: requests.Response, context: str):
    if resp.status_code >= 400:
        raise RuntimeError(f"{context} failed: {resp.status_code} {resp.text[:1000]}")
    return resp

# -----------------------------
# Auth
# -----------------------------
def get_credential():
    # DefaultAzureCredential will try managed identity first inside Automation
    return DefaultAzureCredential(exclude_shared_token_cache_credential=True)

def get_token(credential, scope: str) -> str:
    token = credential.get_token(scope)
    return token.token

def graph_session(credential) -> requests.Session:
    token = get_token(credential, GRAPH_SCOPE)
    s = _new_session()
    s.headers["Authorization"] = f"Bearer {token}"
    s.headers["ConsistencyLevel"] = "eventual"
    return s

def spo_session(credential, base_url: str) -> requests.Session:
    # base_url is any site url under the tenant (e.g., https://tenant.sharepoint.com)
    token = get_token(credential, SPO_SCOPE)
    s = _new_session()
    s.headers["Authorization"] = f"Bearer {token}"
    # SharePoint REST wants verbose JSON by default; keep nometadata to reduce payload
    return s

# -----------------------------
# Utility
# -----------------------------
def sleep_backoff(note: str, secs: float = 2.0):
    log.info(f"{note} (sleep {secs:.1f}s)")
    time.sleep(secs)

def site_parts(site_url: str):
    p = urlparse(site_url)
    host = p.netloc
    server_rel = p.path  # starts with /sites/... or /teams/...
    return host, server_rel

# -----------------------------
# Graph helpers
# -----------------------------
def graph_get(s: requests.Session, url: str, params=None) -> requests.Response:
    resp = s.get(url, params=params or {}, timeout=TIMEOUT)
    return resp

def graph_list_sites(s: requests.Session, include_personal=False):
    """
    Primary path: Graph site search (requires Sites.Read.All).
    Returns list of dicts with at least: {id, webUrl, name, isPersonal}
    """
    base = "https://graph.microsoft.com/v1.0/sites"
    q = "*"
    url = f"{base}?search={quote(q)}"
    out = []
    while True:
        r = graph_get(s, url)
        if r.status_code == 403:
            raise PermissionError("Graph site search denied (need Sites.Read.All or Sites.Selected with grants).")
        _ensure_ok(r, "Graph site search")
        data = r.json()
        for site in data.get("value", []):
            web = site.get("webUrl") or ""
            personal = "/personal/" in web.lower() or "-my.sharepoint.com" in web.lower()
            if personal and not include_personal:
                continue
            out.append({
                "id": site.get("id"),
                "name": site.get("name"),
                "webUrl": web,
                "isPersonal": personal
            })
        nxt = data.get("@odata.nextLink")
        if not nxt:
            break
        url = nxt
    return out

def graph_get_usage_map(s: requests.Session):
    """
    Optional. Requires Graph Reports.Read.All (Application).
    Returns dict: { webUrl_lower: last_activity_date_str }
    On 403 returns empty dict.
    """
    url = "https://graph.microsoft.com/v1.0/reports/getSharePointSiteUsageDetail(period='D7')"
    r = graph_get(s, url)
    if r.status_code == 403:
        log.warning("Graph Reports denied (need Reports.Read.All). Skipping LastActivity.")
        return {}
    _ensure_ok(r, "Graph getSharePointSiteUsageDetail")
    # The reports API returns CSV in the response body (text/plain)
    # Try to detect content; some SDKs wrap it. Here we assume plain text.
    text = r.text
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {}
    headers = [h.strip('"') for h in lines[0].split(",")]
    last_activity_idx = headers.index("LastActivityDate") if "LastActivityDate" in headers else None
    url_idx = headers.index("SiteUrl") if "SiteUrl" in headers else None
    m = {}
    for ln in lines[1:]:
        cols = [c.strip('"') for c in ln.split(",")]
        try:
            u = (cols[url_idx] or "").strip().lower()
            last = cols[last_activity_idx] if last_activity_idx is not None else ""
            if u:
                m[u] = last
        except Exception:
            continue
    return m

# -----------------------------
# SharePoint REST helpers
# -----------------------------
def spo_get(s: requests.Session, url: str, params=None) -> requests.Response:
    return s.get(url, params=params or {}, timeout=TIMEOUT)

def spo_post(s: requests.Session, url: str, payload: dict, headers=None) -> requests.Response:
    h = {"Content-Type": "application/json;odata=nometadata"}
    if headers:
        h.update(headers)
    return s.post(url, headers=h, data=json.dumps(payload), timeout=TIMEOUT)

def spo_patch(s: requests.Session, url: str, payload: dict, etag="*") -> requests.Response:
    h = {
        "IF-MATCH": etag,
        "X-HTTP-Method": "MERGE",
        "Content-Type": "application/json;odata=nometadata"
    }
    return s.post(url, headers=h, data=json.dumps(payload), timeout=TIMEOUT)

def ensure_list_and_fields(sp_sess: requests.Session, site_url: str, list_title: str):
    """
    Ensures the registry list exists with required fields using SharePoint REST.
    Fields: Title, SiteUrl (Text, unique), SiteName (Text), LastActivity (DateTime, nullable)
    """
    base = site_url.rstrip("/")
    # Check if list exists
    r = spo_get(sp_sess, f"{base}/_api/web/lists?$filter=Title eq '{list_title}'")
    _ensure_ok(r, "Get lists")
    exists = r.json().get("value", [])
    if not exists:
        log.info("Registry list not found; creating via REST...")
        payload = {
            "Title": list_title,
            "BaseTemplate": 100,  # Generic List
            "AllowContentTypes": True
        }
        r2 = spo_post(sp_sess, f"{base}/_api/web/lists", payload)
        _ensure_ok(r2, "Create list")

    # Ensure fields
    fields = [
        {"InternalName": "SiteUrl", "SchemaXml":
            '<Field Type="Text" Name="SiteUrl" StaticName="SiteUrl" DisplayName="SiteUrl" Required="TRUE" />'},
        {"InternalName": "SiteName", "SchemaXml":
            '<Field Type="Text" Name="SiteName" StaticName="SiteName" DisplayName="SiteName" />'},
        {"InternalName": "LastActivity", "SchemaXml":
            '<Field Type="DateTime" Name="LastActivity" StaticName="LastActivity" DisplayName="LastActivity" Format="DateTime" />'}
    ]
    for f in fields:
        r = spo_get(sp_sess, f"{base}/_api/web/lists/GetByTitle('{list_title}')/fields?$filter=InternalName eq '{f['InternalName']}'")
        _ensure_ok(r, "Get field")
        if not r.json().get("value"):
            log.info(f"Adding missing field: {f['InternalName']}")
            payload = {"SchemaXml": f["SchemaXml"]}
            r2 = spo_post(sp_sess, f"{base}/_api/web/lists/GetByTitle('{list_title}')/fields/CreateFieldAsXml", payload)
            _ensure_ok(r2, f"Create field {f['InternalName']}")

    # Ensure unique index on SiteUrl (best effort)
    try:
        # Make column indexed & unique by creating a list of validation / or unique constraint via field property
        # SharePoint REST doesn't directly set 'EnforceUniqueValues' at createFieldAsXml; do it via field update
        r = spo_get(sp_sess, f"{base}/_api/web/lists/GetByTitle('{list_title}')/fields/GetByInternalNameOrTitle('SiteUrl')")
        _ensure_ok(r, "Get SiteUrl field")
        field = r.json()
        if not field.get("EnforceUniqueValues"):
            log.info("Setting EnforceUniqueValues=true on SiteUrl")
            update = {"EnforceUniqueValues": True, "__metadata": {"type": "SP.FieldText"}}
            r2 = spo_patch(sp_sess, f"{base}/_api/web/lists/GetByTitle('{list_title}')/fields/GetByInternalNameOrTitle('SiteUrl')", update, etag="*")
            _ensure_ok(r2, "Update field uniqueness")
    except Exception as ex:
        log.warning(f"Could not enforce unique values on SiteUrl (continuing): {ex}")

def upsert_item(sp_sess: requests.Session, site_url: str, list_title: str, item: dict):
    """
    Upsert by SiteUrl unique key. Item fields: SiteUrl, SiteName, LastActivity
    """
    base = site_url.rstrip("/")
    site_url_val = item["SiteUrl"].replace("'", "''")  # OData escape
    q = f"{base}/_api/web/lists/GetByTitle('{list_title}')/items?$filter=SiteUrl eq '{site_url_val}'&$select=Id"
    r = spo_get(sp_sess, q)
    _ensure_ok(r, "Query existing item")
    vals = r.json().get("value", [])
    if vals:
        item_id = vals[0]["Id"]
        log.info(f"Updating existing row for {item['SiteUrl']} (Id {item_id})")
        update = {
            "SiteName": item.get("SiteName", ""),
            "LastActivity": item.get("LastActivity") or None
        }
        r2 = spo_patch(sp_sess, f"{base}/_api/web/lists/GetByTitle('{list_title}')/items({item_id})", update, etag="*")
        _ensure_ok(r2, "Update item")
    else:
        log.info(f"Creating row for {item['SiteUrl']}")
        payload = {
            "Title": item.get("SiteName", ""),
            "SiteUrl": item["SiteUrl"],
            "SiteName": item.get("SiteName", ""),
            "LastActivity": item.get("LastActivity") or None
        }
        r2 = spo_post(sp_sess, f"{base}/_api/web/lists/GetByTitle('{list_title}')/items", payload)
        _ensure_ok(r2, "Create item")

# -----------------------------
# Fallback: SharePoint Search (Admin site) for site enumeration
# -----------------------------
def spo_search_sites(sp_admin_sess: requests.Session, admin_site_url: str, include_personal=False):
    """
    Uses SharePoint Search to enumerate sites (contentclass:STS_Site). Requires app access to admin site.
    """
    if not admin_site_url:
        raise RuntimeError("ADMIN_SITE_URL is not set for search fallback.")
    base = admin_site_url.rstrip("/")
    results = []
    start_row = 0
    row_limit = 500
    while True:
        qtext = "contentclass:STS_Site"
        url = f"{base}/_api/search/query?querytext='{quote(qtext)}'&rowlimit={row_limit}&startrow={start_row}"
        r = spo_get(sp_admin_sess, url)
        if r.status_code == 403:
            raise PermissionError("SharePoint Search on admin site denied. Grant the app Read on the admin site.")
        _ensure_ok(r, "Search query")
        data = r.json()
        try:
            primary = data["PrimaryQueryResult"]["RelevantResults"]
            rows = primary["Table"]["Rows"]
        except Exception:
            rows = []
        count = 0
        for row in rows:
            cells = {c["Key"]: c["Value"] for c in row["Cells"]}
            path = cells.get("SPWebUrl") or cells.get("Path") or ""
            title = cells.get("Title") or ""
            if not path:
                continue
            personal = "/personal/" in path.lower() or "-my.sharepoint.com" in path.lower()
            if personal and not include_personal:
                continue
            results.append({
                "id": None,
                "name": title or path.rsplit("/", 1)[-1],
                "webUrl": path,
                "isPersonal": personal
            })
            count += 1
        if count < row_limit:
            break
        start_row += row_limit
    return results

# -----------------------------
# Main
# -----------------------------
def main():
    log.info("Site Registry runbook starting...")

    cred = get_credential()
    # Sessions
    try:
        g_sess = graph_session(cred)
        log.info("Managed Identity token acquired for Graph.")
    except Exception as ex:
        log.warning(f"Graph token acquisition failed, will run without Graph: {ex}")
        g_sess = None

    try:
        sp_root = f"https://{TENANT_NAME}.sharepoint.com"
        sp_sess = spo_session(cred, sp_root)
        log.info("Managed Identity token acquired for SharePoint Online.")
    except Exception as ex:
        log.error(f"SharePoint token acquisition failed: {ex}")
        return 1

    # Ensure registry list exists (REST-only, avoids Graph write requirements)
    try:
        ensure_list_and_fields(sp_sess, REGISTRY_SITE_URL, REGISTRY_LIST)
        log.info(f"Registry list resolved/created: {REGISTRY_SITE_URL} :: {REGISTRY_LIST}")
    except Exception as ex:
        log.error(f"Failed to ensure registry list: {ex}")
        return 1

    # Optional usage map (Graph Reports)
    last_activity_map = {}
    if g_sess is not None:
        try:
            last_activity_map = graph_get_usage_map(g_sess) or {}
            if last_activity_map:
                log.info(f"LastActivity map rows: {len(last_activity_map)}")
            else:
                log.info("LastActivity map not available or empty; continuing without it")
        except PermissionError as ex:
            log.warning(f"Reports permission issue: {ex}")
        except Exception as ex:
            log.warning(f"getSharePointSiteUsageDetail unexpected error (continuing): {ex}")
    else:
        log.info("Graph session not available; skipping LastActivity.")

    # Enumerate sites
    sites = []
    # Try Graph first
    if g_sess is not None:
        try:
            sites = graph_list_sites(g_sess, include_personal=INCLUDE_PERSONAL)
            log.info(f"Enumerated {len(sites)} sites via Graph.")
        except PermissionError as ex:
            log.warning(f"Graph site enumeration denied: {ex}")
        except Exception as ex:
            log.warning(f"Graph site enumeration unexpected error: {ex}")

    # Fallback: SharePoint Search on admin site
    if not sites:
        try:
            sp_admin_sess = spo_session(cred, ADMIN_SITE_URL or sp_root)
            sites = spo_search_sites(sp_admin_sess, ADMIN_SITE_URL or (sp_root + "-admin.sharepoint.com"), include_personal=INCLUDE_PERSONAL)
            log.info(f"Enumerated {len(sites)} sites via SharePoint Search fallback.")
        except Exception as ex:
            log.error(f"Site enumeration failed via fallback: {ex}")
            return 1

    # Upsert into registry
    count = 0
    for s in sites:
        web = s.get("webUrl") or ""
        if not web:
            continue
        name = s.get("name") or web.rsplit("/", 1)[-1]
        last = last_activity_map.get(web.lower())
        item = {
            "SiteUrl": web,
            "SiteName": name,
            "LastActivity": last  # None or ISO string
        }
        try:
            upsert_item(sp_sess, REGISTRY_SITE_URL, REGISTRY_LIST, item)
            count += 1
        except Exception as ex:
            log.warning(f"Upsert failed for {web}: {ex}")
    log.info(f"Completed upsert for {count} sites.")
    return 0

if __name__ == "__main__":
    rc = main()
    sys.exit(rc)
