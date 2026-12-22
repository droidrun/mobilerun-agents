# Hosted task clients

**Purpose:** Download screenshots from signed URLs.

**What belongs here / what doesn't:** Signed HTTP transfers only. Hosted task calls live in [`CloudTasks`](../../agent/operators/README.md#hosted-task-history).

**Contents:**
- `__init__.py` — clients package marker.
- `presigned_transfer.py` — signed image downloads without cloud authorization.

**Examples:**

```
content = await SignedHTTP.download(signed_url)
```

**Depends on / used by:** Uses HTTPX. Called by `mobilerun agent trajectory --out`.
