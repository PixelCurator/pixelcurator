# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in PixelCurator, please report it
**privately** by email to **yves.vogl@mac.com**. Do not open a public issue for
security-sensitive problems.

Please include:

- a description of the vulnerability and its potential impact,
- step-by-step instructions to reproduce it, and
- any relevant logs, screenshots, or proof-of-concept code.

## Response and Disclosure

You can expect an initial acknowledgement within **5 business days**. We aim to
investigate and provide a remediation plan or fix within **30 days** of a valid
report, depending on severity and complexity. We will keep you informed of
progress and coordinate responsible disclosure once a fix is available.

## Supported Versions

PixelCurator is under active development. Security fixes are applied to the
latest `main` branch.

## Local Review Server

`server.py` binds to `127.0.0.1` only and guards every request: the `Host`
header must be a loopback name with the bound port (DNS-rebinding defence),
requests marked `Sec-Fetch-Site: cross-site`/`same-site` are refused, and every
non-GET request must carry a same-origin `Origin` header and, if it has a
body, `Content-Type: application/json`. No CORS headers are sent.
