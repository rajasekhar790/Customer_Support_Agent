---
id: kb-api-rate-limit
title: API rate limits
category: product
---
# API rate limits

| Plan | Requests/minute | Burst |
|------|-----------------|-------|
| Starter | 60 | 120 |
| Pro | 600 | 1200 |
| Enterprise | Custom | Custom |

Exceeding the limit returns HTTP 429 with a `Retry-After` header. Use exponential backoff.
